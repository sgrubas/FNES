"""
fnes.FNES, the solver, and Result, what it returns.
"""
import json
import os
import time
import warnings
from functools import cached_property
import numpy as np
from . import media
from .core import ray as RK, sweep
from .core.heads import Heads
from .core.medium import Q4, Q6, own
from .compilation import first_use, gpu
from .progress import Bar

PANELS = 1024                                                       # the most panels of a ray
ROUGH = 1e-8                                                        # tol while the rays found serve other queries
CUTS = np.array([(a, b) for a in range(8) for b in range(a + 3, 11)])           # the pieces of a ray that serve other pairs, from a to b tenths of its length
BENDS = 0.05, 0.15, 0.45                                            # how far bent copies of a pair's ray are set aside, over the distance of its ends
SECTIONS = {2: 16, 3: 8}                                            # the panels of these starts, by dimension
ROUNDS = 100                                                        # the most rounds in which rays serve other queries (up to 25 were seen)
FEW = 1000, 300                                                     # queries from which on solve(device='auto') uses the GPU; if thorough


class FNES:
    """ First-arrival traveltimes, rays and amplitudes in a velocity model, 2-D or 3-D:
            solver = fnes.FNES(medium, xs)              # one source xs; without xs: any pair of points
            solver.fit()                                # seconds to minutes: trains the starting rays, without data
            r = solver.solve(X)                         # X (n, d) receivers, or (n, 2 d) pairs (x_s, x_r)
            r.T, r.gradient, r.rays(100), r.amplitude   # see Result
            solver.save('solver.npz'); solver = fnes.FNES.load('solver.npz')
        fit() trains a few heads, polynomials that give a ray for every query, by Fermat's principle: the mean of their lowest
        traveltime is minimized. solve() starts from the heads' rays and takes the best of them to the minimum by Newton's
        method, to rounding. The rays found serve the other queries as starts, too, until nothing changes. The result is the first
        arrival if one of the starts lies in its valley; more heads and more queries in one call miss fewer """
    def __init__(self, medium, xs=None, heads=None, degree=None, numbers=8):
        """ medium: fnes.Grid or fnes.Formula; xs: the source, or None for pairs; heads: their number (None: 1, 4 or 8 by how
            strongly the model focuses rays); a head gives `numbers` coefficients of a ray's heading as polynomials of `degree`
            (None: 3, but 2 for pairs in 3-D, whose cubics have 3 times as many weights) """
        degree = (2 if xs is None and medium.dim == 3 else 3) if degree is None else degree
        if heads is not None and heads < 1 or numbers < 1 or degree < 0:
            raise ValueError(f'heads, numbers: at least 1, degree: at least 0, not {heads}, {numbers}, {degree}')
        first_use(medium.dim, numbers)
        self.medium, self.dim = medium, medium.dim
        self.xs = None if xs is None else np.array(xs, float).ravel()
        if self.xs is not None and len(self.xs) != self.dim:
            raise ValueError(f'xs: the {self.dim} coordinates of one source, not {xs!r}')
        if self.xs is not None and self._outside(self.xs[None])[0]:
            raise ValueError(f'the source {self.xs.tolist()} is outside the model, {list(medium.xmin)} to {list(medium.xmax)}')
        if heads is None:
            p = medium.focusing()
            heads = 1 if p < 1.5 else 4 if p < 15 else 8
        self.heads = Heads(medium, self.xs, int(heads), int(numbers), int(degree))
        self.history = []

    def __repr__(self):
        return f"FNES({self.dim}-D, {'pairs' if self.xs is None else 'one source'}, {self.heads.K} heads, {self.heads.theta.size} numbers)"

    def fit(self, n_train=None, iters=300, stop=1e-4, max_runtime=900, seed=0, progress=True, device='auto'):
        """ Trains the heads on n_train random queries (4000 receivers or 16000 pairs) until 10 iterations lower the mean
            traveltime by less than `stop` of it, or for at most `iters` iterations or max_runtime seconds (None: no limit).
            device: 'cpu', 'gpu' (NVIDIA, with numba-cuda and cupy; grids only) or 'auto', the GPU if it can be used.
            Returns self; self.history: the mean traveltime by iteration """
        on_gpu = self._gpu(device)
        X = self.medium.sample(n_train or (16000 if self.xs is None else 4000), self.xs, seed)
        until = np.inf if max_runtime is None else time.time() + max_runtime
        with Bar(on=progress, total=iters, desc=f"training {self.heads.K} head{'s' * (self.heads.K > 1)}", unit=' iterations') as bar:
            bar.show('')
            self.heads.start(X, *self.medium.linear())
            self.history = self.heads.fit(X, iters=iters, stop=stop, until=until, gpu=on_gpu,
                                          each=lambda f: bar.step(f'mean T {f:.6g}'))
            bar.show(f'mean T {self.history[-1]:.6g}', total=len(self.history) - 1)
        if time.time() > until:
            warnings.warn(f'fit() stopped at its time limit, max_runtime = {max_runtime:g} s, after {len(self.history) - 1} iterations',
                          stacklevel=2)
        return self

    def solve(self, X, paths=True, neighbours=None, thorough=False, steps=4, window=0.01, tol=1e-14, device='auto'):
        """ The first arrivals at the queries X: receivers (n, d), or pairs (n, 2 d) = (x_s, x_r). Returns a Result.
            paths: keep the rays (Result.rays and .frechet need them; about 2-10 kB each, in rough models up to 50)
            neighbours: compare every query's ray with those of its so many nearest queries (None: 8), and start again from theirs where they promise an
            earlier arrival, until nothing changes. More (24) find more of the first arrivals; 0 is the fastest, treats every query
            on its own, and with paths=False needs the least memory
            thorough: for pairs in rough models, around obstacles, or if they are few. In place of that comparison every pair starts again from
            pieces of the rays of other pairs (`neighbours` of them, None: 24) and from bent copies of its own ray, until nothing changes. This
            finds most of the first arrivals that the comparison misses, for 10,000 pairs in 2 to 9 times the time on the GPU, 7 to 13 on the CPU
            steps: Newton steps for every head's ray before those slower than the best one by more than the fraction `window` are
            dropped; tol: the square of the direction's and the slowness's relative error on a ray's panels at which they are fine enough (no
            bound of T's error: 1e-8 changed T by up to 2e-6)
            device: 'cpu', 'gpu' (grids only), or 'auto': the GPU, if there is one, from 1000 queries on, 300 if thorough """
        X = np.atleast_2d(np.asarray(X, float))
        d, H, n = self.dim, self.heads, len(X)
        if X.shape[1] != (d if self.xs is not None else 2 * d):
            raise ValueError(f"X: {f'receivers (n, {d})' if self.xs is not None else f'pairs (n, {2 * d})'}, not an array of shape {X.shape}")
        neighbours = (24 if thorough else 8) if neighbours is None else neighbours
        if neighbours < 0 or steps < 0 or window < 0 or not tol > 0:
            raise ValueError(f'neighbours, steps, window: at least 0, tol: above 0, not {neighbours}, {steps}, {window}, {tol}')
        if thorough and self.xs is not None:
            raise ValueError('thorough is for pairs of points; with one source, neighbours=24 finds more of the first arrivals')
        if np.any(np.isnan(H.theta)):
            raise ValueError('the solver is not trained yet: call fit() first')
        out = np.any([self._outside(P) for P in np.split(X, X.shape[1] // d, 1)], 0)
        if np.any(out):
            warnings.warn(f'{np.sum(out)} of {n} queries have a point outside the model: their results are nan', stacklevel=2)
            X = np.where(out[:, None], np.resize(H.lo if self.xs is None else self.xs, X.shape[1]), X)              # nothing to solve
        if self.xs is None:                                         # a pair and its reverse are one computation: T(a, b) = T(b, a)
            c = X[:, d:] - X[:, :d]
            turn = c[np.arange(n), np.argmax(c != 0, 1)] < 0
            X = np.where(turn[:, None], np.roll(X, d, 1), X)
        r, more = Result(self, *H.ends(X)), thorough or neighbours > 0 and n > 1
        device = 'cpu' if device == 'auto' and n < FEW[bool(thorough)] else device
        rays, q, rough = _Rays(r, self._gpu(device), paths or more), np.arange(n), max(tol, ROUGH) if more else tol
        rays.run('solve', q, lambda i, b: (*H.rays(X[i], 8), steps, window, 1e-3, 40, rough))
        if more:
            start, panels = rays.start.copy(), rays.panels.copy()
            (self._pieces if thorough else self._neighbours)(r, rays, neighbours, rough)
            q, new = np.flatnonzero(rays.panels), np.flatnonzero((rays.start != start) & (panels > 0))      # (no panels: x_r = x_s, or no ray found)
            rays.again(q, rays.start[q], rays.panels[q], tol)
            rays.again(new, start[new], panels[new], tol, r.T[new])             # no query gets a later time from the others
        r.first, r.DT, r.U = rays.in_order() if paths else (None, None, None)
        r._eikonal()
        if self.xs is None:
            r._reverse(turn)
        if np.any(out):
            r.T[out], r.fall[out], r.residual[out], r.xs, r.xr = np.nan, 1, np.nan, np.where(out[:, None], np.nan, r.xs), np.where(out[:, None], np.nan, r.xr)
        return r

    def _neighbours(self, r, rays, k, tol):
        """ solve's starts from the neighbours' rays, until no neighbour promises an earlier arrival. Of pairs, also the reversed ones are
            neighbours: T(a, b) = T(b, a) stays """
        from scipy.spatial import cKDTree
        n, d, k, Z = len(r), self.dim, min(k, len(r) - 1), np.concatenate([r.xs, r.xr], 1)
        J = cKDTree(Z if self.xs is not None else np.concatenate([Z, np.roll(Z, d, 1)])).query(Z, k + 1, workers=-1)[1][:, 1:]
        tried, best = np.full((n, k), np.inf), np.empty(n, np.int64)
        for _ in range(ROUNDS):
            sweep.carry(self.heads.D, Z, r.T, r.dT, r.d2T, J, tried, best)
            q = np.flatnonzero(best >= 0)
            if not len(q):
                break
            j, back = J[q, best[q]] % n, J[q, best[q]] >= n
            tried[q, best[q]] = r.T[j]
            rays.again(q, rays.start[j], rays.panels[j], tol, r.T[q] * (1 - 1e-5), back)

    def _pieces(self, r, rays, k, tol):
        """ solve's thorough search for pairs: starts from the rays found so far, until they give no earlier arrival. For every pair: the
            4 k + 1 pieces whose ends are nearest to the pair's, there or back, but only one of a ray and k at most (a piece of a first arrival
            is one, too); and copies of its own ray, set aside across it by w |x_r - x_s| sin(m pi t), for m = 1, 2, 3 and the widths w in BENDS """
        from scipy.spatial import cKDTree
        n, d, c, D, C, new = len(r), self.dim, len(CUTS), self.heads.D, r.xr - r.xs, rays.panels > 0
        e = 2 * np.pi * np.arange(6) / 6
        side = np.array([[1.], [-1.]]) if d == 2 else np.stack([np.cos(e), np.sin(e)], 1)
        side = np.einsum('jk,nke->nje', side, RK.frames(D, C)) * np.linalg.norm(C, axis=1)[:, None, None]
        m, w, j = (x.ravel() for x in np.meshgrid([1., 2., 3.], BENDS, np.arange(side.shape[1]), indexing='ij'))
        ask = np.flatnonzero(np.any(C, 1))
        for _ in range(ROUNDS):
            if not np.any(new):
                break
            (first, DT, U), found = rays.in_order(), np.flatnonzero(rays.panels)
            P = np.empty((n, 11, d))
            sweep.points(D, r.xs, r.xr, first, DT, U, np.arange(11) / 10, P)
            Z = np.concatenate([P[found][:, CUTS[:, 0]], P[found][:, CUTS[:, 1]]], 2).reshape(-1, 2 * d)
            Z = np.concatenate([Z, np.roll(Z, d, 1)])
            J = cKDTree(Z).query(np.concatenate([r.xs, r.xr], 1)[ask], min(4 * k + 1, len(Z)), workers=-1)[1]
            i, J = np.repeat(ask, J.size // len(ask)), J.ravel()
            ray = found[J % (len(found) * c) // c]
            o = np.unique(i * n + ray, return_index=True)[1]                    # the nearest piece of every ray, ..
            o = np.sort(o[ray[o] != i[o]])
            o = o[np.arange(len(o)) - np.searchsorted(i[o], i[o]) < k]          # .. the k nearest of these, ..
            o = o[new[ray[o]]]                                                  # .. those that were not there before
            q = np.flatnonzero(new)
            own, z = np.repeat(q, len(m)), np.zeros(len(o))
            i, cut = np.concatenate([i[o], own]), np.concatenate([CUTS[J[o] % c] / 10, np.tile([0., 1.], (len(own), 1))])
            # the arguments of sweep.copies for every start: the ray, the piece's ends, in reverse?, the bend's m and its width across the ray
            x = (np.concatenate([ray[o], own]), *cut.T, np.concatenate([J[o] >= len(found) * c, np.zeros(len(own), bool)]),
                 np.concatenate([z, np.tile(m, len(q))]), np.concatenate([np.zeros((len(o), d)), (w[:, None] * side[q][:, j]).reshape(-1, d)]))
            o = np.argsort(i, kind='stable')
            x, i, T = [np.ascontiguousarray(y[o]) for y in x], i[o], r.T.copy()
            q = np.unique(i)
            f = np.searchsorted(i, np.append(q, n))

            def starts(_, b):
                o = f[b.start:b.stop + 1]
                s = slice(o[0], o[-1])
                D0, U0 = np.empty((o[-1] - o[0], SECTIONS[d])), np.empty((o[-1] - o[0], SECTIONS[d], d, sweep.NP))
                sweep.copies(D, C[i[s]], first[:-1], np.diff(first), DT, U, *(y[s] for y in x), D0, U0)
                return o - o[0], D0, U0, 16, 0.01, 0.01, 40, tol
            rays.run('solve', q, starts, r.T[q] * (1 - 1e-5), 8)                # (about 8 times as many panels per query as the heads have)
            new = r.T < T * (1 - 1e-5)

    def _gpu(self, device):
        """ does fit or solve go to the GPU? """
        grid = isinstance(self.medium, media.Grid)
        if device not in ('auto', 'cpu', 'gpu') or device == 'gpu' and not grid:
            raise ValueError(f"device: 'auto', 'cpu' or 'gpu', not {device!r}" if grid else 'a Formula needs the CPU')
        on_gpu = device != 'cpu' and grid and gpu(required=device == 'gpu')
        if on_gpu:
            first_use(self.dim, self.heads.q, 'gpu')
        return on_gpu

    def _outside(self, P):
        """ which of the points P (n, d) lie outside the model's box by more than (single-precision) rounding, or are not finite """
        lo, hi = np.asarray(self.medium.xmin), np.asarray(self.medium.xmax)
        return ~np.all(np.maximum(lo - P, P - hi) <= 1e-6 * np.max(hi - lo), 1)

    def save(self, path):
        """ the heads and the velocity model in one .npz file """
        H = self.heads
        meta = dict(format=1, heads=H.K, degree=H.degree, numbers=H.q)
        np.savez_compressed(path, theta=H.theta, meta=json.dumps(meta), **({} if self.xs is None else dict(xs=self.xs)), **media.state(self.medium))

    @staticmethod
    def load(path):
        """ the solver saved by save() """
        if not os.path.exists(path) and os.path.exists(f'{path}.npz'):                      # numpy adds .npz to a name without it
            path = f'{path}.npz'
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d['meta']))
            if meta.pop('format', None) != 1:
                raise ValueError(f'{path} is not a file of this version of FNES')
            s = FNES(media.from_state(d), d['xs'] if 'xs' in d.files else None, **meta)
            s.heads.theta[:] = d['theta']
        return s


class _Rays:
    """ the rays of a Result while solve() works on it: their panels one after the other in the order in which they came (keep) """
    def __init__(self, r, on_gpu, keep):
        n, d = r.xr.shape
        r.T, r.dT, r.d2T, r.fall = np.full(n, np.inf), np.full((n, 2 * d), np.nan), np.full((n, 2 * d, 2 * d), np.nan), np.ones(n)
        self.r, self.start, self.panels, self.DT, self.U = r, np.zeros(n, np.int64), np.zeros(n, np.int64), [np.empty(0)], [np.empty((0, d, sweep.NP))]
        if on_gpu:
            from .core.gpu import Solver
        self.kernels, self.keep = (Solver if on_gpu else sweep.Solver)(r.solver.heads, PANELS), keep

    def run(self, kernel, q, args, least=None, parts=1):
        """ the kernel for the queries q, a block b (or one of its `parts`) at a time, with its arguments args(q[b], b); what is faster than
            `least` replaces the query's result, and its ray """
        r, n = self.r, self.kernels.BLOCK // parts
        for a in range(0, len(q), n):
            b = slice(a, a + n)
            i = q[b]
            top = np.full(len(i), np.inf) if least is None else least[b]
            *out, M, DT, U = getattr(self.kernels, kernel)(r.xs[i], r.xr[i], *args(i, b), top, self.keep)
            ok = out[0] < top
            for x, y in zip((r.T, r.dT, r.d2T, r.fall), out):
                x[i[ok]] = y[ok]
            if self.keep:
                self.start[i[ok]], self.panels[i[ok]] = sum(map(len, self.DT)) + (np.cumsum(M) - M)[ok], M[ok]
                self.DT.append(DT)
                self.U.append(U)

    def again(self, q, start, panels, tol, least=None, back=None):
        """ the queries q start again from the rays of so many panels at `start`, in reverse where back """
        back, (DT, U) = np.zeros(len(q), bool) if back is None else back, self.arrays()
        self.run('again', q, lambda i, b: (back[b], start[b], panels[b], DT, U, 40, tol), least)

    def arrays(self):
        self.DT, self.U = [np.concatenate(self.DT)], [np.concatenate(self.U)]
        return self.DT[0], self.U[0]

    def in_order(self):
        """ (first, DT, U): ray q has the panels first[q] .. first[q + 1] - 1 """
        first = np.concatenate([[0], np.cumsum(self.panels)])
        i, (DT, U) = np.arange(first[-1]) + np.repeat(self.start - first[:-1], self.panels), self.arrays()
        return (first, DT, U) if len(i) == len(DT) and np.array_equal(i, np.arange(len(i))) else (first, DT[i], U[i])


class Result:
    """ The first arrivals at n queries:
            T (n,)                       traveltimes
            gradient, source_gradient    dT / dx_r, dT / dx_s (n, d): the slowness vectors at the ends of the ray (the second reversed)
            dT (n, 2 d), d2T (n, 2 d, 2 d)       all first and second derivatives with respect to (x_s, x_r)
            rays(m)                      points along the rays (n, m, d)
            spreading, amplitude (n,)    geometrical spreading and the ray amplitude
            frechet()                    dT / d(velocity samples or the formula's parameters)
            converged (n,)               False where Newton's method did not reach its tolerance
            residual (n,)                how far |dT / dx| v was from 1 at the ends before it was set to 1: about the relative error of dT
        At the source itself T = 0 and its derivatives are nan; everything is nan for points outside the model """
    def __init__(self, solver, xs, xr):
        self.solver, self.xs, self.xr, self.dim = solver, xs, xr, xr.shape[1]

    def __len__(self):
        return len(self.T)

    def __repr__(self):
        return f'Result({len(self)} rays, {np.sum(self.converged)} converged)'

    @property
    def gradient(self):
        return self.dT[:, self.dim:]

    @property
    def source_gradient(self):
        return self.dT[:, :self.dim]

    @property
    def converged(self):
        return self.fall < 1e-7

    def _eikonal(self):
        """ |dT / dx| = 1 / v at both ends, by construction: the ray gives the directions t of dT, and of d2T the parts across them; the parts along
            them are the derivatives of the equation: (d2T / dx2) t = grad(1 / v), and 0 for the mixed ones """
        d, self.residual = self.dim, np.zeros(len(self))
        for a in range(0, len(self), 1 << 16):                      # queries at a time, for the memory
            q = slice(a, a + (1 << 16))
            H, P = self.d2T[q], np.zeros_like(self.d2T[q])
            K = P.copy()
            for x, k in ((self.xs, slice(d)), (self.xr, slice(d, 2 * d))):
                g, (v, dv, _) = self.dT[q, k], self.solver.medium.vgh(x[q])
                p = np.linalg.norm(g, axis=1)
                t, dn = g / p[:, None], -dv / v[:, None] ** 2
                c = t[:, :, None] * (dn - 0.5 * np.sum(t * dn, 1)[:, None] * t)[:, None]
                P[:, k, k], K[:, k, k] = np.eye(d) - t[:, :, None] * t[:, None], c + c.transpose(0, 2, 1)
                self.residual[q] = np.maximum(self.residual[q], np.abs(p * v - 1))
                self.dT[q, k] = t / v[:, None]
            self.d2T[q] = P @ H @ P + K

    def _reverse(self, turn):
        """ the pairs with turn (n,) from their other end """
        d, q = self.dim, np.flatnonzero(turn)
        self.xs[q], self.xr[q] = self.xr[q], self.xs[q]
        self.dT[q], self.d2T[q] = np.roll(self.dT[q], d, 1), np.roll(self.d2T[q], (d, d), (1, 2))
        if self.U is not None:
            f, m = self.first, np.diff(self.first)
            p = np.flatnonzero(np.repeat(turn, m))
            o = np.repeat(f[:-1] + f[1:] - 1, m)[p] - p                             # the panels in reverse
            self.DT[p], self.U[p] = self.DT[o], -self.U[o, :, ::-1]

    def _paths(self):
        if self.U is None:
            raise ValueError('solve(X, paths=False) kept no rays')
        H = self.solver.heads
        return H.D, self.xs, self.xr, self.first, self.DT, self.U

    def rays(self, m=101):
        """ (n, m, d): m points of every ray, equally far apart along it; m may also be the fractions of its length """
        t = np.linspace(0, 1, m) if np.ndim(m) == 0 else own(m)
        out = np.empty((len(self), len(t), self.dim))
        sweep.points(*self._paths(), t, out)
        return out

    @cached_property
    def spreading(self):
        """ geometrical spreading L = n_s / sqrt|det M|, M = d2T / dx_s dx_r between the planes across the ray at its ends; 2-D: n_s / |M|.
            In a constant velocity L is the distance """
        d = self.dim
        a, b = [g / np.linalg.norm(g, axis=1, keepdims=True) for g in (self.source_gradient, self.gradient)]
        M = self.d2T[:, :d, d:]
        # the determinant across the ray: M maps along the ray to nothing, so det(M + a b^T) = +- det(M across)
        with np.errstate(all='ignore'):                             # nan at the source, infinite at a caustic
            D = np.abs(np.linalg.det(M + a[:, :, None] * b[:, None]))
            return np.linalg.norm(self.source_gradient, axis=1) / (D if d == 2 else np.sqrt(D))

    @cached_property
    def amplitude(self):
        """ the amplitude of a point source of unit strength in ray theory, for a constant density: sqrt(v_r / (v_s L)) in 2-D, sqrt(v_r / v_s) / L
            in 3-D (in a constant velocity: one over the distance, in 2-D one over its square root). The same in both directions in 3-D; in 2-D
            amplitude * sqrt(v_s) is """
        ns, nr = np.linalg.norm(self.source_gradient, axis=1), np.linalg.norm(self.gradient, axis=1)
        return np.sqrt(ns / nr) / (np.sqrt(self.spreading) if self.dim == 2 else self.spreading)

    def frechet(self):
        """ dT / dv along the rays, to first order in a change of the model. Grid: a scipy LinearOperator J (n, number of samples),
            dT = J @ dV.ravel(), J.T @ r; Formula: an array (n, number of parameters) in the order of medium.param_names """
        from scipy.sparse import csr_array, vstack
        from scipy.sparse.linalg import LinearOperator
        (D, *_), H, med, d = self._paths(), self.solver.heads, self.solver.medium, self.dim
        grid = isinstance(med, media.Grid)
        shape, J = tuple(int(k) for k in med.c.shape) if grid else (len(med.p),), []
        for a in range(0, len(self), 1024):                         # rays at a time, for the memory of their nodes
            b, first = slice(a, a + 1024), self.first[a:a + 1025]
            args = *H.args[:2], D, self.xs[b], self.xr[b], first, self.DT, self.U, np.min(med.h) if grid else np.inf
            s = np.zeros(len(first), np.int64)
            sweep.nodes(*args, s, np.empty((0, sweep.NP, d)), np.empty((0, sweep.NP)))
            np.cumsum(s, out=s)
            X, W = np.empty((s[-1], sweep.NP, d)), np.empty((s[-1], sweep.NP))
            sweep.nodes(*args, s, X, W)
            if not grid:
                g = (W[..., None] * med.dv_dp(X.reshape(-1, d)).reshape(*W.shape, -1)).sum(1)
                J.append(np.stack([g[i:j].sum(0) for i, j in zip(s[:-1], s[1:])]))
                continue
            row = np.zeros(len(s), np.int64)
            args = H.args[1], Q6 if med.order == 5 else Q4, D, shape, s, X, W, row
            sweep.rows(*args, np.empty(0, np.int64), np.empty(0))
            np.cumsum(row, out=row)
            index, value = np.empty(row[-1], np.int64), np.empty(row[-1])
            sweep.rows(*args, index, value)
            J.append(csr_array((value, index, row), (len(row) - 1, int(np.prod(shape)))))
        if not grid:
            return np.concatenate(J + [np.empty((0, len(med.p)))])
        C, F = vstack(J + [csr_array((0, int(np.prod(shape))))]).tocsr(), [med.coef_map(k) for k in range(d)]

        def apply(V, F):
            for k in range(d):
                V = np.moveaxis(np.tensordot(F[k], V, (1, k)), 0, k)
            return V.ravel()
        return LinearOperator((len(self), med.V.size), matvec=lambda v: C @ apply(v.reshape(med.V.shape), F),
                              rmatvec=lambda r: apply((C.T @ r.ravel()).reshape(shape), [f.T for f in F]), dtype=float)
