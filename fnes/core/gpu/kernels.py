"""
The GPU's kernels, a thread for every ray. This file is loaded twice, in the packages gpu.single and gpu.double: the medium.py, ray.py, sweep.py
and vec.py next to it are those of that precision.
"""
from numba import cuda
from numba.cuda.core import config
from . import ray, sweep
from .medium import Q3, Q4, Q8
from .vec import FM, constants, local1, local2
from ....compilation import cache


def kernel(f):
    with cache(config):
        return cuda.jit(cache=True, fastmath=FM)(constants(f))


@kernel
def times(PP, SP, BR, P, Z, XS, XR, A, T):
    """ training: T (n, K) of the headings A """
    i = cuda.grid(1)
    n, k = i // T.shape[1], i % T.shape[1]
    if n < len(T):
        c = local1(Q3)
        for j in range(len(Z[0])):
            c[j] = XR[n, j] - XS[n, j]
        T[n, k] = ray.ray_time(PP, SP, BR, P, Z, XS[n], c, A[n, k])


@kernel
def terms(PP, SP, BR, P, Z, XS, XR, A, T, G, H, E):
    """ training: T, dT/da, d2T/da2, dT/dx_r of one heading A per query """
    n = cuda.grid(1)
    if n < len(T):
        c = local1(Q3)
        for j in range(len(Z[0])):
            c[j] = XR[n, j] - XS[n, j]
        T[n] = ray.ray(PP, SP, BR, P, Z, XS[n], c, A[n], G[n], H[n], E[n])


# solving: 8 threads for every ray (vec.py)
@cuda.jit(device=True)
def mine(w, t):
    """ the thread t's part of the rays' arrays w = (e, X, B, u, v, S, A, z, dt, dt's scratch) of sweep.scratch, their last axis over the threads """
    e, X, B, u, v, S, A, z, dt, b = w
    s = slice(t, t + 1)
    return e[..., s], X[..., s], B[..., t], u[..., s], v[..., s], S[..., s], A[:, :, :, s], z[..., s], dt[..., t], b[..., t]


@kernel
def refine(PP, SP, BR, D, XS, XR, M, top, steps, few, tol, w, T, fall, E, H, Mo):
    """ `steps` Newton steps for rays of M panels until the fall of T is below few T; then (tol > 0) those faster than top to the tolerance.
        T, the last fall, dT, d2T, the panels Mo """
    t = cuda.grid(1)
    i = t // 8
    if i < len(T):
        e, X, B, u, v, S, a, z, dt, b = mine(w, t)
        c, lam, F, Q, s, r, n = local1(Q3), local1(Q3), local2(Q8, Q8), local2(Q4, Q4), local1(Q8), 0.0, M[i]
        for j in range(len(D)):
            c[j] = XR[i, j] - XS[i, j]
            r += c[j] * c[j]
        x, n, fl = sweep.resolve(PP, SP, BR, D, dt, u, n, r, top[i], XS[i], c, steps, few, tol, e, X, B, S, lam, a, F, z, s, Q, v, b)
        if tol > 0.0 and x < top[i]:
            sweep.ends(D, F, Q, lam, s, sweep.RHO * x / r, E[i], H[i])
        T[i], Mo[i], fall[i] = x, n, fl
