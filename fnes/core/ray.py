"""
A ray given by its heading, its traveltime and all first and second derivatives, in 2-D and 3-D.
    x(t) = x_s + l int_0^t u,  t in [0, 1]        u: unit vectors, the direction of x_r - x_s turned by the heading h
    h(t) = a_0 + sum_{j=1..q} a_j P_j(2 t - 1)    in 2-D an angle; in 3-D a vector across x_r - x_s: u = cos|h| along + sinc|h| h
The a_j are orthonormal Legendre numbers, scalars (2-D) or 2-vectors (3-D). Two numbers close the path: a_0, so that it ends straight
ahead, and the length l. The integrals: M equal panels of 8 Gauss-Legendre nodes; T = l int n(x(t)) dt.
Z = (D, Qm, Qq, Qo): tuples whose lengths are d, M, q and q (d - 1).
"""
import numpy as np
from .medium import KW, RAW, Q3, Q4, Q6, Q8, Q10, Q19, medium, slowness
from .vec import njit, prange, real, TINY, set, add, fma, dot, local1, local2, local3, ints2, sqrt, cos, sin, arctan2

NP = 8                                                              # nodes per panel


def _tables(p=NP):
    """ of a panel on (0, 1): the nodes' weights W8 and places Y8, ones, the running integral C and its transpose R, the last two Legendre
        numbers of a panel's values TOP, their interpolation on the halves HALF, all their Legendre numbers VI """
    leg = np.polynomial.legendre
    y, w = leg.leggauss(p)
    V, up = leg.legvander(y, p - 1), leg.legvander(y, p)
    Vi = np.linalg.inv(V)
    I = np.c_[y + 1, np.array([(up[:, n + 1] - up[:, n - 1]) / (2 * n + 1) for n in range(1, p)]).T]
    C = 0.5 * I @ Vi
    half = np.array([leg.legvander(0.5 * (y + s), p - 1) @ Vi for s in (-1, 1)])
    return [np.array(x, real, order='C') for x in (0.5 * w, 0.5 * (1 + y), np.ones(p), C, C.T, Vi[-2:] / np.sqrt(2 * np.arange(p - 2, p)[:, None] + 1), half, Vi)]


W8, Y8, ONE, C, R, TOP, HALF, VI = _tables()


@njit(**RAW)
def across(D, e, l, f):
    """ f (d - 1, d): orthonormal vectors across e, |e| = l """
    if len(D) == 2:
        f[0, 0], f[0, 1] = -e[1] / l, e[0] / l
    else:
        a, b, c = e[0] / l, e[1] / l, e[2] / l
        s = 1.0 if c >= 0.0 else -1.0
        g = -1.0 / (s + c)
        f[0, 0], f[0, 1], f[0, 2] = 1.0 + s * a * a * g, s * a * b * g, -s * a
        f[1, 0], f[1, 1], f[1, 2] = a * b * g, s + b * b * g, -b


@njit(**RAW)
def length(D, c):
    r = 0.0
    for k in range(len(D)):
        r += c[k] * c[k]
    return sqrt(r)


@njit(parallel=True, **KW)
def frames(D, c):
    """ (n, d - 1, d): the vectors across every c (n, d) """
    f = np.empty((len(c), len(D) - 1, len(D)))
    for n in prange(len(c)):
        across(D, c[n], length(D, c[n]), f[n])
    return f


@njit(**RAW)
def sinc(z):
    """ at z = x^2: cos x, s = sin x / x, s2 = (1 / x) ds/dx, s4 = (1 / x) ds2/dx """
    if z < 0.01:
        return (1.0 - z / 2.0 * (1.0 - z / 12.0 * (1.0 - z / 30.0 * (1.0 - z / 56.0 * (1.0 - z / 90.0)))),
                1.0 - z / 6.0 * (1.0 - z / 20.0 * (1.0 - z / 42.0 * (1.0 - z / 72.0))),
                -1.0 / 3.0 + z / 30.0 * (1.0 - z / 28.0 * (1.0 - z / 54.0 * (1.0 - z / 88.0))),
                1.0 / 15.0 - z / 210.0 * (1.0 - z / 36.0 * (1.0 - z / 66.0 * (1.0 - z / 104.0))))
    x = sqrt(z)
    c, s = cos(x), sin(x) / x
    s2 = (c - s) / z
    return c, s, s2, -(s + 3.0 * s2) / z


@njit(**RAW)
def shape(P, D, a, h, s, J):
    """ h (d - 1, M, 8) from the numbers a (q, d - 1) and their polynomials P (q, M, 8), with the mean that ends the path on the line;
        s (4, M, 8): sinc's; J (d - 1, d - 1) = d(int u across)/da_0; returns int u along """
    n, M = len(D) - 1, len(h[0])
    U, m_ = local1(D), real(M)
    for k in range(n):
        for b in range(M):
            set(h[k, b], a[0, k], P[0, b])
            for j in range(1, len(P)):
                add(h[k, b], a[j, k], P[j, b])
    for it in range(30):
        for k in range(n):
            U[k] = 0.0
            for m in range(n):
                J[k, m] = 0.0
        U[n] = 0.0
        for b in range(M):
            for i in range(NP):
                z = 0.0
                for k in range(n):
                    z += h[k, b, i] * h[k, b, i]
                c, s0, s2, s4 = sinc(z)
                s[0, b, i], s[1, b, i], s[2, b, i], s[3, b, i] = c, s0, s2, s4
                U[n] += W8[i] * c
                for k in range(n):
                    U[k] += W8[i] * s0 * h[k, b, i]
                    J[k, k] += W8[i] * s0
                    for m in range(n):
                        J[k, m] += W8[i] * s2 * h[k, b, i] * h[m, b, i]
        r = 0.0
        for k in range(n):
            r += U[k] * U[k]
            for m in range(n):
                J[k, m] /= m_
        r = sqrt(r)
        if not r > TINY * abs(U[n]):
            break
        g = arctan2(r, U[n]) / (r / U[n]) / m_                               # Newton's step, exact at once for d = 2
        U[0], U[n - 1] = inverse(D, J, U[0], U[n - 1])
        for k in range(n):
            for b in range(M):
                for i in range(NP):
                    h[k, b, i] -= g * U[k]
    return U[n] / m_


@njit(**RAW)
def inverse(D, J, a, b):
    """ J^-1 (a, b); in 2-D J^-1 a, twice """
    if len(D) == 2:
        return a / J[0, 0], a / J[0, 0]
    q = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    return (J[1, 1] * a - J[0, 1] * b) / q, (J[0, 0] * b - J[1, 0] * a) / q


@njit(**RAW)
def line(D, l, h, s, X):
    """ X (d, M, 8) = l int_0^t u: the ray's points in its frame """
    v = local1(Q8)
    d, M = len(D), len(X[0])
    l = l / real(M)
    for k in range(d):
        t = 0.0
        for b in range(M):
            for i in range(NP):
                v[i] = (s[1, b, i] * h[k, b, i] if k < d - 1 else s[0, b, i]) * l
                X[k, b, i] = t
            for i in range(NP):
                add(X[k, b], v[i], R[i])
            t += dot(W8, v)


@njit(**RAW)
def ray_time(PP, SP, BR, P, Z, xs, c, a):
    """ T alone """
    D, Qm, _, _ = Z
    d, M = len(D), len(Qm)
    f, J, x, r, W, I = local2(D, D), local2(D, D), local1(Q3), local1(Q10), local2(Q19, Q8), ints2(Q3, Q6)
    h, s, X = local3(D[1:], Qm, Q8), local3(Q4, Qm, Q8), local3(D, Qm, Q8)
    rc = length(D, c)
    across(D, c, rc, f)
    l = rc / shape(P, D, a, h, s, J)
    for k in range(d):
        f[d - 1, k] = c[k] / rc
    line(D, l, h, s, X)
    T = 0.0
    for b in range(M):
        for i in range(NP):
            for k in range(d):
                t = xs[k]
                for m in range(d):
                    t += X[m, b, i] * f[m, k]
                x[k] = t
            T += W8[i] * slowness(PP, SP, BR, D, x, r, W, I)
    return abs(l) * T / real(M)


@njit(**RAW)
def ray(PP, SP, BR, P, Z, xs, c, a, g, H, end):
    """ T; dT/da into g (q, d - 1), d2T/da2 into H (q (d - 1), q (d - 1)), dT/dx_r into end """
    D, Qm, Qq, Qo = Z
    d, M, q, nm = len(D), len(Qm), len(Qq), len(Qo)
    n, m_ = d - 1, real(M)
    f, J, x, r, W, I = local2(D, D), local2(D, D), local1(Q3), local1(Q10), local2(Q19, Q8), ints2(Q3, Q6)
    G, lam, y, e, v8 = local2(D, D), local1(D), local1(D), local1(D), local1(Q8)
    h, s, X, L = local3(D[1:], Qm, Q8), local3(Q4, Qm, Q8), local3(D, Qm, Q8), local3(D, Qm, Q8)
    S, K2 = local3(Q6, Qm, Q8), local3(Q3, Qm, Q8)                              # upper triangles (d, d), (d - 1, d - 1)
    rc = length(D, c)
    across(D, c, rc, f)
    l = rc / shape(P, D, a, h, s, J)
    for k in range(d):
        f[d - 1, k] = c[k] / rc
    line(D, l, h, s, X)
    T, m0 = 0.0, 0.0
    for b in range(M):                                                          # the medium, in the frame f: L, S = dT/dX, d2T/dX2
        for i in range(NP):
            for k in range(d):
                t = xs[k]
                for m in range(d):
                    t += X[m, b, i] * f[m, k]
                x[k] = t
            medium(PP, SP, BR, D, x, r, W, I)
            v = l * W8[i] / m_
            T += v * r[0]
            for k in range(d):
                t = 0.0
                for m in range(d):
                    t += f[k, m] * r[1 + m]
                L[k, b, i] = v * t
                m0 += v * t * X[k, b, i]
            for k in range(d):                                                  # G = f (second derivatives)
                o = 1 + d
                for m in range(d):
                    G[k, m] = 0.0
                for m in range(d):
                    G[k, m] += f[k, m] * r[o]
                    o += 1
                    for j in range(m + 1, d):
                        G[k, m] += f[k, j] * r[o]
                        G[k, j] += f[k, m] * r[o]
                        o += 1
            o = 0
            for k in range(d):
                for m in range(k, d):
                    t = 0.0
                    for j in range(d):
                        t += G[k, j] * f[m, j]
                    S[o, b, i] = v * t
                    o += 1
    # L = dLagrangian/du at the nodes; lam along c from the length, across it from the mean heading
    for k in range(d):
        t = 0.0
        for b in range(M - 1, -1, -1):
            set(v8, l / m_, L[k, b])
            set(L[k, b], t, W8)
            for i in range(NP):
                add(L[k, b], v8[i], C[i])
            t += dot(v8, ONE)
    lam[n] = -(T + m0) / rc
    y[0] = y[n - 1] = 0.0
    for b in range(M):
        for i in range(NP):
            t = 0.0
            for k in range(n):
                t += L[k, b, i] * h[k, b, i]
            t = s[2, b, i] * t - s[1, b, i] * L[n, b, i]
            for k in range(n):
                y[k] += s[1, b, i] * L[k, b, i] + t * h[k, b, i]
    lam[0], t = inverse(D, J, y[0], y[n - 1])                                   # (J is symmetric)
    if d == 3:
        lam[1] = t
    for k in range(n):
        lam[k] = -lam[k] / l
    for k in range(d):
        t = 0.0
        for m in range(d):
            t -= lam[m] * f[m, k]
        end[k] = t
        for b in range(M):
            add(L[k, b], l * lam[k] / m_, W8)
    for b in range(M):                                                          # at every node: L = dL/dh (d - 1), K2 = d2L/dh2
        for i in range(NP):
            t = 0.0
            for k in range(n):
                t += L[k, b, i] * h[k, b, i]
            u, v, z = L[n, b, i], s[2, b, i] * t - s[1, b, i] * L[n, b, i], s[3, b, i] * t - s[2, b, i] * L[n, b, i]
            o = 0
            for k in range(n):
                for m in range(k, n):
                    K2[o, b, i] = z * h[k, b, i] * h[m, b, i] + s[2, b, i] * (L[k, b, i] * h[m, b, i] + L[m, b, i] * h[k, b, i])
                    if m == k:
                        K2[o, b, i] += v
                    o += 1
            for k in range(n):
                L[k, b, i] = s[1, b, i] * L[k, b, i] + v * h[k, b, i]
    # every number's change of the mean heading p, and of the length r0
    p, r0, N = local2(Qo, D), local1(Qo), local2(Qo, D)
    for j in range(q):
        for k in range(n):
            o, t = j * n + k, 0.0
            g[j, k] = 0.0
            e[0] = e[n - 1] = 0.0
            for b in range(M):
                g[j, k] += dot(P[j, b], L[k, b])
                for i in range(NP):                                             # int du
                    v = W8[i] * P[j, b, i]
                    for m in range(n):
                        e[m] += v * s[2, b, i] * h[m, b, i] * h[k, b, i]
                    e[k] += v * s[1, b, i]
                    t += v * s[1, b, i] * h[k, b, i]
            r0[o] = l * t / (m_ * rc)
            u, v = inverse(D, J, e[0], e[n - 1])
            p[o, 0] = -u / m_
            if d == 3:
                p[o, 1] = -v / m_
            for m in range(d):
                N[o, m] = 0.0
    for o in range(nm):
        for m in range(o + 1):
            H[o, m] = 2.0 * (r0[o] * g[m // n, m % n] + r0[m] * g[o // n, o % n] - T * r0[o] * r0[m])
    # panel by panel: the changes ph of the heading, V of the points; the second derivatives
    ph, V, Y = local3(Qo, D, Q8), local3(Qo, D, Q8), local2(Q6, Q8)
    for b in range(M):
        for o in range(nm):
            j, k = o // n, o % n
            for m in range(n):
                set(ph[o, m], p[o, m], ONE)
            add(ph[o, k], 1.0, P[j, b])
            for m in range(d):
                for i in range(NP):
                    t = 0.0
                    for z in range(n):
                        t += h[z, b, i] * ph[o, z, i]
                    v8[i] = (s[1, b, i] * ph[o, m, i] + s[2, b, i] * h[m, b, i] * t if m < n else -s[1, b, i] * t) * (l / m_)
                set(V[o, m], N[o, m], ONE)
                for i in range(NP):
                    add(V[o, m], v8[i], R[i])
                add(V[o, m], r0[o], X[m, b])
                N[o, m] += dot(W8, v8)
        for o in range(nm):
            for k in range(6):
                set(Y[k], 0.0, ONE)
            z = 0
            for k in range(d):                                                  # Y = (S V, K2 ph)
                for m in range(k, d):
                    fma(Y[k], S[z, b], V[o, m])
                    if m > k:
                        fma(Y[m], S[z, b], V[o, k])
                    z += 1
            z = 0
            for k in range(n):
                for m in range(k, n):
                    fma(Y[d + k], K2[z, b], ph[o, m])
                    if m > k:
                        fma(Y[d + m], K2[z, b], ph[o, k])
                    z += 1
            for m in range(o + 1):
                t = H[o, m]
                for k in range(d):
                    t += dot(Y[k], V[m, k])
                for k in range(n):
                    t += dot(Y[d + k], ph[m, k])
                H[o, m] = t
    for o in range(nm):
        for m in range(o):
            H[m, o] = H[o, m]
    return T


# ------------------------------------------------------------------------------------------------ all rays
@njit(parallel=True, **KW)
def times(PP, SP, BR, P, Z, XS, XR, A, T):
    """ T (n, K) of the rays with headings A (n, K, q, d - 1) from XS to XR (n, d) """
    D, Qm, Qq, Qo = Z
    for n in prange(len(XR)):
        for k in range(A.shape[1]):
            T[n, k] = ray_time(PP, SP, BR, P, (D, Qm, Qq, Qo), XS[n], XR[n] - XS[n], A[n, k])


@njit(parallel=True, **KW)
def terms(PP, SP, BR, P, Z, XS, XR, A, T, G, H, E):
    """ T (n,), dT/da (n, q, d - 1), d2T/da2 (n, q (d - 1), q (d - 1)), dT/dx_r (n, d) at A (n, q, d - 1) """
    D, Qm, Qq, Qo = Z
    for n in prange(len(XR)):
        T[n] = ray(PP, SP, BR, P, (D, Qm, Qq, Qo), XS[n], XR[n] - XS[n], A[n], G[n], H[n], E[n])
