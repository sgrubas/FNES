"""
The heads: every ray that FNES stores is a heading (ray.py) given by polynomials of its end points.

A head gives the q numbers a_j of a heading (2-D: scalars; 3-D: vectors, of which the part across x_r - x_s counts) as polynomials
of total degree `degree`: of the receiver (one source), or of the pair's midpoint and half difference, where only the terms that
reverse the heading with the pair are kept, so that T(x_s, x_r) = T(x_r, x_s) for every weight. Training minimizes the mean over
queries of the lowest head's traveltime by a damped Newton method, one small matrix per head: the sum of the rays' own second
derivatives, with the absolute values of the sum's eigenvalues, so that every step goes down.
"""
import time
from itertools import product
import numpy as np
from . import ray as RK, sweep
from .medium import edges, own, tables

PANELS = 16                                                         # per ray in training


class Heads:
    """ theta (K, P): the weights of K heads; xs: the source, None for pairs (queries (n, 2 d)) """
    def __init__(self, medium, xs=None, K=8, q=8, degree=3):
        self.med, self.K, self.q, self.degree = medium, K, q, degree
        self.xs, d = None if xs is None else np.asarray(xs, float), medium.dim
        self.lo, self.hi, self.args = np.asarray(medium.xmin, float), np.asarray(medium.xmax, float), (*tables(medium), edges(medium))
        self.d, self.D, c = d, (0,) * d, 1 if d == 2 else 3
        E = np.array([e for e in product(range(degree + 1), repeat=d if xs is not None else 2 * d) if sum(e) <= degree])
        odd = np.zeros(len(E), bool) if xs is not None else E[:, d:].sum(1) % 2 == 1
        self.E = np.concatenate([E[~odd], E[odd]])
        n, j = int(np.sum(~odd)), np.arange(q * c).reshape(q, c)
        o = 1 if d == 2 else 0
        parts = [(slice(0, n), j)] if xs is not None else [(slice(0, n), j[o::2]), (slice(n, None), j[1 - o::2])]
        self.parts, self.P = [], 0                                  # (terms, numbers, place among the weights)
        for t, m in parts:
            s = len(self.E[t]) * m.size
            self.parts.append((t, m.ravel(), slice(self.P, self.P + s)))
            self.P += s
        self.theta = np.full((K, self.P), np.nan)                    # until fit()

    def legendre(self, M):
        """ the numbers' polynomials (q, M, 8) at the nodes of M equal panels """
        t = (np.arange(M)[:, None] + RK.Y8) / M
        return np.ascontiguousarray((np.polynomial.legendre.legvander(2 * t - 1, self.q)[..., 1:] * np.sqrt(2 * np.arange(1, self.q + 1) + 1)).transpose(2, 0, 1))

    def sizes(self, M):
        return self.D, (0,) * M, (0,) * self.q, (0,) * (self.q * (self.d - 1))

    def ends(self, X):
        """ (x_s, x_r) of the queries """
        s, r = (np.broadcast_to(self.xs, X.shape), X) if self.xs is not None else (X[:, :self.d], X[:, self.d:])
        return own(s), own(r)

    def features(self, X):
        """ the terms (n, F), and the map (n, d - 1, 1 or 3) from a head's numbers to the components across x_r - x_s """
        c, h = 0.5 * (self.lo + self.hi), 0.5 * (self.hi - self.lo)
        s, r = self.ends(X)
        y = (r - c) / h if self.xs is not None else np.concatenate([(0.5 * (s + r) - c) / h, 0.5 * (r - s) / h], 1)
        V = [np.polynomial.chebyshev.chebvander(y[:, i], self.degree) for i in range(y.shape[1])]
        return np.prod([v[:, e] for v, e in zip(V, self.E.T)], 0), np.ones((len(X), 1, 1)) if self.d == 2 else RK.frames(self.D, r - s)

    def headings(self, Phi, theta=None):
        """ a (n, K, q, d - 1); Phi: features(X), in numpy or cupy """
        (F, J), xp = Phi, xp_of(Phi[0])
        th, A = xp.asarray(self.theta if theta is None else theta), xp.empty((self.K, len(F), self.q * J.shape[2]))
        for t, m, o in self.parts:
            A[:, :, m] = F[:, t] @ th[:, o].reshape(self.K, -1, len(m))
        return xp.ascontiguousarray(A.reshape(self.K, len(F), self.q, J.shape[2]).transpose(1, 0, 2, 3) @ J[:, None].transpose(0, 1, 3, 2))

    def system(self, Phi, s, G, H):
        """ the gradient and the Hessian over one head's weights of a sum over the queries s with dT/da G, d2T/da2 H. The Hessian is added
            up in single precision: fit() only takes the direction of a step from it """
        F, J, xp = Phi[0][s], Phi[1][s], xp_of(Phi[0])
        n, q, c = len(F), self.q, J.shape[2]
        G = (G @ J).reshape(n, -1)
        if c > 1:
            H = (H.reshape(n, -1, c - 1) @ J).reshape(n, q * (c - 1), -1).transpose(0, 2, 1)
            H = (xp.ascontiguousarray(H).reshape(n, -1, c - 1) @ J).reshape(n, q * c, -1)
        b, B, H, F4 = xp.empty(self.P), xp.empty((self.P, self.P)), H.astype(np.float32), F.astype(np.float32)
        for i, (t, m, o) in enumerate(self.parts):
            b[o] = (F[:, t].T @ G[:, m]).ravel()
            for u, k, p in self.parts[:i + 1]:
                M = 0.0
                for a in range(0, n, 2000):
                    f, g = F4[a:a + 2000, t], F4[a:a + 2000, u]
                    M = M + (f[:, :, None] * g[:, None]).reshape(len(f), -1).T @ H[a:a + 2000][:, m][:, :, k].reshape(len(f), -1)
                B[o, p] = M.reshape(f.shape[1], g.shape[1], len(m), len(k)).transpose(0, 2, 1, 3).reshape(B[o, p].shape)
                B[p, o] = B[o, p].T
        return (b, B) if xp is np else (b.get(), B.get())

    def times(self, X, A, M=PANELS):
        """ T (n, K) of the headings A on M panels """
        T = np.empty(A.shape[:2])
        RK.times(*self.args, self.legendre(M), self.sizes(M), *self.ends(X), A, T)
        return T

    def rays(self, X, M):
        """ starts of the core's solve: the heads' rays on M equal panels, those of query i from o[i] on: o, the panels' lengths, their directions """
        U = np.empty((len(X) * self.K, M, self.d, 8))
        sweep.heads(self.D, self.legendre(M), *self.ends(X), self.headings(self.features(X)), U)
        return self.K * np.arange(len(X) + 1), np.full((len(U), M), 1 / M), U

    def terms(self, X, A, M=PANELS):
        """ T (n,), dT/da, d2T/da2, dT/dx_r of one heading per query (ray.py) """
        n, m = len(X), self.q * (self.d - 1)
        out = np.empty(n), np.empty((n, self.q, self.d - 1)), np.empty((n, m, m)), np.empty((n, self.d))
        RK.terms(*self.args, self.legendre(M), self.sizes(M), *self.ends(X), A, *out)
        return out

    def start(self, X, v0, g):
        """ the arc of the linear velocity v0 + g . x, and a fan of arcs about it: to both sides (2-D), all around (3-D); for pairs
            along g, so that it reverses with the pair """
        s, r = self.ends(X)
        R, f, Phi, n = np.linalg.norm(r - s, axis=1)[:, None], RK.frames(self.D, r - s), self.features(X), len(X)
        gp, vm = f @ g, v0 + 0.5 * (s + r) @ g
        gn = np.maximum(np.linalg.norm(gp, axis=1), 1e-300)
        al = -gp * (np.where(vm > 0, np.arctan(np.minimum(1, 0.5 * R[:, 0] * gn / np.where(vm > 0, vm, 1))), 0) / gn)[:, None]
        across = f @ (g / np.linalg.norm(g) if np.any(g) else np.eye(self.d)[-1])
        if self.d == 2:
            across *= R / np.max(self.hi - self.lo)
        H = np.broadcast_to(np.eye(self.q * (self.d - 1)), (n,) + (self.q * (self.d - 1),) * 2)
        for k in range(self.K):
            lab, th = 1 - 2 * k / max(self.K - 1, 1), 2 * np.pi * k / self.K
            G = np.zeros((n, self.q, self.d - 1))
            G[:, 0] = ((lab * across if self.xs is None else lab if self.d == 2 else np.array([np.cos(th), np.sin(th)])) - al) / np.sqrt(3)
            b, B = self.system(Phi, slice(None), G, H)
            self.theta[k] = -np.linalg.solve(B + 1e-6 * np.trace(B) / self.P * np.eye(self.P), b)

    def fit(self, X, M=PANELS, iters=300, stop=1e-4, until=np.inf, each=None, gpu=False):
        """ trains on the queries X until 10 iterations lower the objective by less than `stop` of it, or the time `until`; returns its
            history; each(objective): called after every iteration """
        if gpu:
            from .gpu import Rays as rays
        else:
            rays = Rays
        E = rays(self, X, M)
        xp, n = E.xp, len(X)

        def lowest(th):                                             # the objective, and every query's head
            T = E.times(self.headings(E.Phi, th))
            return float(T.min(1).mean(dtype=float)), T.argmin(1)
        (f, k), lam = lowest(self.theta), 1e-2
        hist = [f]
        for it in range(iters):
            G, H = E.terms(self.headings(E.Phi)[xp.arange(n), k])
            sys = []                                                # per head: its number, its Hessian's eigenvalues and vectors, Q' gradient
            for j in map(int, xp.unique(k)):
                s = xp.flatnonzero(k == j)
                b, B = self.system(E.Phi, s, G[s], H[s])
                e, Q = E.eigh(B)
                sys.append((j, e, Q, Q.T @ b))
            for _ in range(20):
                th, fall = self.theta.copy(), 0.0
                for j, e, Q, b in sys:                              # Newton's step, downhill also along the directions of negative curvature
                    y = -b / (np.abs(e) + max(lam, 1e-13) * np.abs(e).mean())
                    th[j] += Q @ y
                    fall -= np.sum(b * y + 0.5 * e * y * y) / n     # what the quadratic model promises
                f, kn = lowest(th)
                if f < hist[-1]:
                    break
                lam = max(lam, 1e-12) * 4
            else:
                break
            fall = (hist[-1] - f) / fall
            self.theta, k, lam = th, kn, lam / 5 if fall > 0.5 else lam if fall > 0.1 else 3 * lam
            hist.append(f)
            if each:
                each(f)
            if len(hist) > 10 and hist[-11] - f < stop * f or time.time() > until:
                break
        return hist


class Rays:
    """ the rays of the queries X on M panels, for fit (fnes.core.gpu.Rays: the same on the GPU) """
    xp, eigh = np, staticmethod(np.linalg.eigh)

    def __init__(self, heads, X, M):
        self.heads, self.X, self.M, self.Phi = heads, X, M, heads.features(X)

    def times(self, A):
        """ T (n, K) of the headings A """
        return self.heads.times(self.X, A, self.M)

    def terms(self, A):
        """ dT/da, d2T/da2 of one heading per query """
        return self.heads.terms(self.X, A, self.M)[1:3]


def xp_of(x):
    """ the library of the array x: numpy, or cupy """
    return np if isinstance(x, np.ndarray) else __import__('cupy')
