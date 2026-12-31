"""
Training and solving on an NVIDIA GPU: medium.py, ray.py and sweep.py of fnes.core, compiled for it by numba.cuda through this package's vec.py, in
single and in double precision (packages `single` and `double`, made here), and the kernels of kernels.py.
"""
import os
import sys
import warnings
from importlib import import_module
from types import ModuleType
import cupy
import numpy as np
from .. import sweep
from ..medium import WALL


def _load(name):
    here, p = os.path.dirname(__file__), ModuleType(f'{__name__}.{name}')
    sys.modules[p.__name__], p.__path__ = p, [here, os.path.dirname(here)]
    return import_module(f'{p.__name__}.kernels')


single, double = _load('single'), _load('double')
REAL = {single: np.float32, double: np.float64}


def up(x, real):
    return tuple(up(a, real) for a in x) if isinstance(x, tuple) else cupy.asarray(np.ascontiguousarray(x, real))


def run(kernel, n, *args):
    """ the kernel on n threads """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                             # numba's, about small tasks
        kernel[(n + 127) // 128, 128](*args)


def from_corner(heads):
    """ the medium's tables for coordinates that start at the box's lower corner: single precision has too few digits for large ones """
    PP, SP, BR = heads.args[0], *(x.copy() for x in heads.args[1:])
    for k, lo in enumerate(heads.lo):
        SP[12 + 8 * k] -= lo
        BR[WALL + 5 * k:WALL + 5 * k + 2] -= lo
    return PP, SP, BR


class Rays:
    """ core.heads.Rays on the GPU: the rays in single precision, the sums over the queries in double """
    xp = cupy

    def __init__(self, heads, X, M):
        self.Z = heads.sizes(M)
        self.args = *up((*from_corner(heads), heads.legendre(M)), np.float32), self.Z, *up(tuple(x - heads.lo for x in heads.ends(X)), np.float32)
        self.Phi = tuple(map(cupy.asarray, heads.features(X)))

    def _run(self, f, A, *shapes):
        out = [cupy.empty(s, np.float32) for s in shapes]
        run(f, out[0].size, *self.args, cupy.ascontiguousarray(A.astype(np.float32)), *out)
        return out

    def times(self, A):
        """ T (n, K) of the headings A """
        return self._run(single.times, A, A.shape[:2])[0]

    def terms(self, A):
        """ dT/da, d2T/da2 of one heading per query """
        n, m = len(A), len(self.Z[3])
        return self._run(single.terms, A, (n,), A.shape, (n, m, m), (n, len(self.Z[0])))[1:3]

    @staticmethod
    def eigh(B):
        """ eigenvalues and vectors; the GPU is faster for large matrices only """
        return np.linalg.eigh(B) if len(B) < 300 else tuple(x.get().astype(float) for x in cupy.linalg.eigh(cupy.asarray(B, np.float32)))


class Solver:
    """ sweep.solve and sweep.again on the GPU: the rays go to their minimum in single precision, on the panels that resolve them to COARSE, and
        in double precision from there """
    BLOCK, MEMORY = 16384, 1.5e9                                    # queries in one call; bytes for the rays being solved
    COARSE = 1e-10                                                  # tol in single precision
    STEPS, FEW = 10, 256                                            # a ray that needs more steps goes on in the next launch, of so many rays at least

    def __init__(self, heads, most):
        self.d, self.D, self.most, self.cpu = heads.d, heads.D, most, sweep.Solver(heads, most)
        self.lo, self.args = heads.lo, {k: (*up(from_corner(heads), real), heads.D) for k, real in REAL.items()}
        cupy.get_default_memory_pool().free_all_blocks()            # what earlier calls left for reuse is not free for the device
        free = cupy.cuda.Device().mem_info[0]
        if free < 1e8:
            raise MemoryError(f"only {free / 1e6:.0f} MB of the GPU's memory are free: close other programs that use it, or solve with device='cpu'")
        self.buffer = cupy.empty(int(min(self.MEMORY, free // 2)), np.uint8)                                # one: pieces of many sizes would fill the GPU

    def _scratch(self, k, panels, n=None):
        """ a kernel's arrays for n rays (None: as many as there is memory for) of up to so many panels """
        d = self.d
        s = [(panels + j, *a) for j, a in ((0, (d,)), (0, (d,)), (1, (d,)), (0, (d,)), (0, (d,)), (0, (d + d * (d + 1) // 2 + 1,)),
                                           (0, (d - 1, d, 8)), (0, (d - 1,)), (0, ()), (0, ()))]
        if n is None:
            return max(int(len(self.buffer) // (8 * sum(map(np.prod, s)) * REAL[k](0).nbytes)), 1)
        w, o = [], 0
        for a in s:
            m = 8 * n * int(np.prod(a)) * REAL[k](0).nbytes
            w.append(self.buffer[o:o + m].view(REAL[k]).reshape(*a, 8 * n))
            o += m
        w[6] = w[6].swapaxes(3, 4)
        return tuple(w)

    def solve(self, XS, XR, o, D0, U0, kh, pre, near, steps, tol, T, keep):
        n, M0, q = len(XR), D0.shape[1], np.repeat(np.arange(len(XR)), np.diff(o))
        ok = np.any(XS != XR, 1)
        i = np.flatnonzero(ok[q])
        q, rays = q[i], (np.full(len(i), M0), *up((D0[i].ravel(), U0[i].reshape(-1, self.d, 8)), np.float32))
        for m, few, part, same in ((kh, 1e-8, pre, 0), (steps, 1e-7, np.inf, 1e-6)):    # a few steps for every ray; the best ones to their minimum
            t, _, _, _, rays = self._refine(single, XS[q], XR[q], rays, m, 0, None, few)
            t, best = np.where(np.isfinite(t), t, np.inf), T.copy()
            np.minimum.at(best, q, t)
            i = np.lexsort((t, q))
            a, s = q[i], t[i]
            new = np.isfinite(s) & (s <= best[a] * (1 + part))
            new[1:] &= (a[1:] != a[:-1]) | (s[1:] * (1 - same) >= s[:-1])    # without repetitions
            i = i[new]
            q, t, rays = q[i], t[i], self._take(rays, i)
        return self._finish(n, ok, XS, XR, q, t, near, rays, steps, tol, T, keep)

    def again(self, XS, XR, back, start, panels, DT, U, steps, tol, T, keep):
        j = np.arange(panels.sum()) - np.repeat(np.cumsum(panels) - panels, panels)
        b = np.repeat(back, panels)
        j = np.repeat(start, panels) + np.where(b, np.repeat(panels, panels) - 1 - j, j)
        u = U[j]
        u[b] = -u[b][..., ::-1]
        q = np.flatnonzero(panels)
        return self._finish(len(XR), panels > 0, XS, XR, q, np.zeros(len(q)), 0, (panels[q], *up((DT[j], u), np.float32)), steps, tol, T, keep)

    def _finish(self, n, ok, XS, XR, q, t0, near, rays, steps, tol, top, keep):
        """ for every query the first arrival, to the tolerance, among its rays (ray i: query q[i], time t0[i] on a few panels): the best one
            first, then those that are not later than it by more than `near`. The few rays that take many steps, for which all the others would
            wait, go to the CPU """
        o, top = np.lexsort((t0, q)), np.full(n, np.inf) if top is None else top
        first = np.diff(q[o], prepend=-1) > 0
        best, parts = np.full(n, np.inf), []
        for i in (o[first], o[~first]):
            i = i[t0[i] <= best[q[i]] * (1 + near)]
            x = self._refine(single, XS[q[i]], XR[q[i]], self._take(rays, i), self.STEPS, max(tol, self.COARSE), top[q[i]])
            np.minimum.at(best, q[i], x[0])
            parts.append((q[i], *x))
        z = self._join(parts)
        done = z[2] < 1e-7
        near = z[1] <= best[z[0]] * np.where(done, 1 + 1e-5, 1 + 1e-3)
        a, slow = self._pick(z, near & done & (z[1] < top[z[0]])), self._pick(z, near & ~done)     # (a slow ray can still get below top)
        if tol < self.COARSE:
            a = a[0], *self._refine(double, XS[a[0]], XR[a[0]], a[-1], self.STEPS, tol, top[a[0]])
            done = a[2] < 1e-7
            a, slow = self._pick(a, done), self._join([slow, self._pick(a, ~done)])
        q, m = slow[0], slow[-1][0]
        if len(q):
            t, E, H, fall, *r = self.cpu.again(XS[q], XR[q], np.zeros(len(q), bool), np.cumsum(m) - m, m, *(x.get().astype(float) for x in slow[-1][1:]), steps, tol, top[q], True)
            a = self._join([a, (q, t, fall, E, H, (r[0], *up(tuple(r[1:]), float)))])
        o = np.lexsort((a[1], ~(a[2] < 1e-7), a[0]))
        q, t, fall, E, H, rays = self._pick(a, o[np.diff(a[0][o], prepend=-1) > 0])
        M, out = np.zeros(n, np.int64), (np.where(ok, np.inf, 0.0), np.full((n, 2 * self.d), np.nan), np.full((n, 2 * self.d, 2 * self.d), np.nan), np.where(ok, 1.0, 0.0))
        for x, y in zip((*out, M), (t, E, H, fall, rays[0])):
            x[q] = y
        return *out, M, *(x.get().astype(float) if keep else np.empty((0, *x.shape[1:])) for x in rays[1:])

    def _pick(self, x, i):
        """ of the rays x = (queries, T, falls, dT, d2T, (panels, their lengths, directions)) those of i """
        i = np.flatnonzero(i) if i.dtype == bool else i
        return *(y[i] for y in x[:-1]), self._take(x[-1], i)

    @staticmethod
    def _join(parts):
        *x, r = zip(*parts)
        return *map(np.concatenate, x), (np.concatenate([y[0] for y in r]), *(cupy.concatenate([y[j] for y in r]) for j in (1, 2)))

    @staticmethod
    def _panels(M):
        """ the panels of rays of M panels one after the other: their rays and their places on them """
        return cupy.nonzero(cupy.arange(int(M.max(initial=0)))[None] < cupy.asarray(M)[:, None])

    def _take(self, rays, i):
        """ the rays i of (M, DT, U): their numbers of panels, the panels' lengths and directions one after the other """
        M, DT, U = rays
        r, p = self._panels(M[i])
        j = cupy.asarray((np.cumsum(M) - M)[i])[r] + p
        return M[i], DT[j], U[j]

    def _refine(self, k, XS, XR, rays, steps, tol, top, few=1e-7, launches=20):
        """ kernels.refine for rays from XS to XR; returns T, the last falls, dT, d2T, the rays """
        n, d, M = len(XR), self.d, rays[0]
        T, fall, E, H = np.full(n, np.inf), np.ones(n), np.full((n, 2 * d), np.nan), np.full((n, 2 * d, 2 * d), np.nan)
        order, a, parts = np.argsort(-M, kind='stable'), 0, []
        while a < n:                                                # rays of similar length together, with room for more panels
            room = int(M[order[a]]) if tol == 0 else min(max(64, 3 * int(M[order[a]])), self.most)
            b = order[a:a + self._scratch(k, room)]
            a += len(b)
            m, dt, u = self._take(rays, b)
            r, p = self._panels(m)
            w = self._scratch(k, room, len(b))
            w[3].reshape(room, d, len(b), 8)[p, :, r], w[8].reshape(room, len(b), 8)[p, r] = u, dt[:, None]
            real = REAL[k]
            out = [cupy.full((len(b), *s), np.nan, real) for s in ((), (), (2 * d,), (2 * d, 2 * d))]
            m, mo = cupy.asarray(m), cupy.empty(len(b), np.int64)
            run(k.refine, 8 * len(b), *self.args[k], *up((XS[b] - self.lo, XR[b] - self.lo), real), m, up(np.full(len(b), np.inf) if top is None else top[b], real), steps, real(few), real(tol), w, *out, mo)
            for x, y in zip((T, fall, E, H), out):
                x[b] = y.get()
            m = mo.get()
            r, p = self._panels(m)
            one = m, w[8][p, 8 * r], w[3].reshape(room, d, len(b), 8)[p, :, r]
            left = np.isfinite(T[b]) & ~(fall[b] < 1e-7) & (m < self.most - 1) if tol else np.zeros(1)
            if np.sum(left) >= self.FEW and launches:               # no time, or no room for their panels: these go on from where they are
                left, rest = np.flatnonzero(left), np.flatnonzero(~left)
                f = b[left]
                T[f], fall[f], E[f], H[f], more = self._refine(k, XS[f], XR[f], self._take(one, left), steps, tol, None if top is None else top[f], launches=launches - 1)
                parts.append((b[rest], self._take(one, rest)))
                parts.append((f, more))
            else:
                parts.append((b, one))
        if n:
            o, rays = self._join(parts)
            rays = self._take(rays, np.argsort(o))
        return T, fall, E, H, rays
