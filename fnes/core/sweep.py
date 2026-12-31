"""
Newton's method for one ray on its directions (2-D and 3-D).

The ray is cut into panels of p Gauss-Legendre nodes; the unknowns are the unit vectors u at the nodes. With e = l R u
(l the ray's length, R a rotation) the points are X(t) = x_s + int_0^t e dt', and T = l int_0^1 n(X) dt, n = 1 / v, under
X(1) = x_r: l and the smallest rotation R satisfy that condition exactly, so T is a function of the directions alone.

A step turns every u in its tangent plane (d - 1 numbers a node). It couples a panel to the next one only through the point
between them: one sweep from the receiver to the source eliminates panel after panel and leaves d + 1 unknowns (the ray's
stretch and the condition's d multipliers), one sweep back gives the step. The same small matrices hold the second derivatives
of T with respect to both end points. Panels are halved where the direction, or the slowness along the ray, is not resolved.
D: a tuple of length d (its length is a constant of the compiled code).
"""
import numpy as np
from .medium import KW, RAW, Q3, Q6, Q8, Q10, Q19, axis, medium, slowness
from .ray import NP, W8, Y8, ONE, C, R, TOP, HALF, VI, across, length, shape
from .vec import njit, prange, real, TINY, ROUND, TRIES, FLOOR, LEFT, set, add, fma, dot, local1, local2, local3, ints2, sqrt, cos, sin, ceil
from .vec import NODES, QN, node, place, at, addat, nset, nadd, nfma, napply, npart, total, cast, gather, copy8, share

RHO = real(1e4)                                                     # stiffness of the end condition (the step does not depend on it)


@njit(**KW)
def path(D, dt, u, M, c, e, X, B):
    """ e (M, d, p) and the points relative to the source, X (M, d, p) at the nodes, B (M + 1, d) at the panels' ends; returns l """
    d, g = len(D), local1(Q8)
    for k in range(d):
        B[0, k] = 0.0
    for b in range(M):
        for k in range(d):
            g_ = gather(u[b, k], g)
            nset(X[b, k], B[b, k], ONE)
            napply(X[b, k], dt[b], g_, R, C)
            B[b + 1, k] = B[b, k] + dt[b] * dot(W8, g_)
    r2, L2, cu = 0.0, 0.0, 0.0
    for k in range(d):
        r2 += c[k] * c[k]
        L2 += B[M, k] * B[M, k]
        cu += c[k] * B[M, k]
    r, L = sqrt(r2), sqrt(L2)
    l, cu = r / L, cu / (r * L)
    A, y, Y = local2(D, D), local1(D), local2(D, QN)
    for i in range(d):                                                          # l times the rotation from the path's end to c
        for k in range(d):
            a, g0 = B[M, i] / L, c[i] / r
            t = 1.0 if i == k else 0.0
            if cu > 1e-12 - 1.0:
                t += 2.0 * g0 * B[M, k] / L - (a + g0) * (B[M, k] / L + c[k] / r) / (1.0 + cu)
            else:
                t = -t
            A[i, k] = l * t
    for b in range(M):
        for k in range(d):
            nset(e[b, k], A[k, 0], u[b, 0])
            nset(Y[k], A[k, 0], X[b, 0])
            for m in range(1, d):
                nadd(e[b, k], A[k, m], u[b, m])
                nadd(Y[k], A[k, m], X[b, m])
        for k in range(d):
            nset(X[b, k], 1.0, Y[k])
    for b in range(M + 1):
        for k in range(d):
            y[k] = 0.0
            for m in range(d):
                y[k] += A[k, m] * B[b, m]
        for k in range(d):
            B[b, k] = y[k]
    return l


@njit(**KW)
def media(PP, SP, BR, D, dt, M, xs, c, l, X, S, lam):
    """ S (M, .., p): dT/dX, d2T/dX2 (upper triangle) and n at the nodes; lam: the multipliers, -dT/dx_r; returns T """
    d = len(D)
    ns = d + d * (d + 1) // 2
    t, m0, r2, x, r, m = 0.0, 0.0, 0.0, local1(Q3), local1(Q10), local2(D, D)
    W, I = local2(Q19, Q8), ints2(Q3, Q6)
    for k in range(d):
        for j in range(d):
            m[k, j] = 0.0
    for b in range(M):
        for i in range(NODES):
            for k in range(d):
                x[k] = xs[k] + X[b, k, i]
            medium(PP, SP, BR, D, x, r, W, I)
            g = l * dt[b] * W8[node(i)]
            for k in range(ns):
                S[b, k, i] = g * r[1 + k]
            S[b, ns, i] = r[0]
            t += g * r[0]
        for k in range(d):
            for j in range(d):
                m[k, j] += npart(S[b, k], X[b, j])
    t = total(t)
    for k in range(d):
        for j in range(d):
            m[k, j] = total(m[k, j])
        m0 += m[k, k]
        r2 += c[k] * c[k]
    for k in range(d):                                                          # no gain from a stretch or a turn of the whole ray
        lam[k] = -(t + m0) * c[k]
        for j in range(d):
            lam[k] -= (m[k, j] - m[j, k]) * c[j]
        lam[k] /= r2
    return t


@njit(**KW)
def tangents(D, e, l, t):
    """ t (d - 1, d, p): the vectors of length l across the panel's e (d, p), |e| = l """
    for i in range(NODES):
        if len(D) == 2:
            t[0, 0, i], t[0, 1, i] = -e[1, i], e[0, i]
        else:
            a, b, c = e[0, i], e[1, i], e[2, i]
            s = 1.0 if c >= 0.0 else -1.0
            g = -1.0 / (s * l + c)
            t[0, 0, i], t[0, 1, i], t[0, 2, i] = l + s * a * a * g, s * a * b * g, -s * a
            t[1, 0, i], t[1, 1, i], t[1, 2, i] = a * b * g, s * l + b * b * g, -b


@njit(**KW)
def newton_step(D, dt, M, e, X, B, S, lam, T, l, damp, rho, A, F, z, s, Q):
    """ the Newton step z (M, d - 1, p) and the fall of T that it predicts (-1 where T has no minimum there); s: the stretch
        and the change of lam; Q (d + 1, d + 1): the inverse of their matrix.
        F (8, 8): the cost to go as a quadratic form of (dX (d), stretch, multipliers (d), 1) at the panel's start;
        A (M, d - 1, d, p, 8): the panels' matrices by the angle and the node of the row, d - 1 blocks of nodes and their coupling to F's
        variables, eliminated """
    d = len(D)
    na, nf, ns = d - 1, 2 * d + 2, d + d * (d + 1) // 2
    p, dB, y, r1, wn = local1(D), local1(D), local1(Q8), local2(D, D), local1(QN)
    t, tg, Sg, SC, Sy, SyC, G = local3(D[1:], D, QN), local3(D[1:], D, Q8), local2(Q10, Q8), local2(Q10, QN), local2(D, QN), local2(D, QN), local2(D, QN)
    V, m, q, W, P, Fn, Fd = local2(D, Q8), local3(D, D, Q8), local1(Q8), local3(Q6, QN, Q8), local2(D, Q8), local2(QN, Q8), local2(D, Q8)
    set(y, 0.0, ONE)
    for i in range(NODES):                                                      # Fn: F's rows, by node
        wn[i] = W8[node(i)]
        set(Fn[i], 0.0, ONE)
        for k in range(d):
            if node(i) == k:
                Fn[i, k], Fn[i, d + 1 + k] = rho, 1.0
            if node(i) == d + 1 + k:
                Fn[i, k] = 1.0
    for k in range(d):
        p[k] = lam[k]
    for b in range(M - 1, -1, -1):
        h = dt[b]
        for k in range(d):
            dB[k] = B[b + 1, k] - B[b, k]
        for i in range(NODES):                                                  # the panel's end moves with its start and the stretch
            for k in range(d):
                Fn[i, d] += dB[k] * Fn[i, k]
        for k in range(d):
            share(Fn, k, Fd[k])
        for i in range(NODES):
            if node(i) == d:
                for k in range(d):
                    add(Fn[i], dB[k], Fd[k])
        tangents(D, e[b], l, t)                                                 # de / dz
        for a in range(na):
            for k in range(d):
                copy8(tg[a, k], t[a, k])
        for o in range(ns):                                                     # sums over the points after a node
            copy8(Sg[o], S[b, o])
            nset(SC[o], 0.0, ONE)
            napply(SC[o], 1.0, Sg[o], C, R)
        for k in range(d):                                                      # the medium's pull when the stretch moves the panel's points
            nset(Sy[k], 1.0, S[b, k])
        o = d
        for k in range(d):
            for j in range(k, d):
                nfma(Sy[k], S[b, o], X[b, j])
                nadd(Sy[k], -B[b, j], S[b, o])
                if j > k:
                    nfma(Sy[j], S[b, o], X[b, k])
                    nadd(Sy[j], -B[b, k], S[b, o])
                o += 1
        x = 0.0
        for k in range(d):
            copy8(q, Sy[k])
            nset(SyC[k], 0.0, ONE)
            napply(SyC[k], 1.0, q, C, R)
            r1[k, 0] = dot(q, ONE)
            x += npart(Sy[k], X[b, k]) + npart(S[b, k], X[b, k])
            nset(G[k], p[k], wn)
            nadd(G[k], 1.0, SC[k])
        x = total(x)
        for i in range(NODES):
            j = node(i)
            for k in range(d):                                                  # the coupling with F's variables
                set(V[k], W8[j], Fd[k])
                V[k, d] += G[k, i] + SyC[k, i]
                V[k, nf - 1] += G[k, i]
            o = d
            for a in range(d):                                                  # d2T / dz_j dz_k
                for f in range(a, d):
                    V[a, f] += SC[o, i]
                    if f > a:
                        V[f, a] += SC[o, i]
                    set(q, W8[j] * Fd[a, f], W8)
                    for n in range(NP):
                        add(q, C[n, j] * Sg[o, n], C[n])
                    set(m[a, f], h * h, q)
                    set(m[f, a], h * h, q)
                    o += 1
            r = damp * T * h * W8[j]
            for k in range(d):
                r -= h * G[k, i] * e[b, k, i]
            for a in range(na):
                set(W[a * d + na, i], h * t[a, 0, i], V[0])
                for k in range(1, d):
                    add(W[a * d + na, i], h * t[a, k, i], V[k])
                for g in range(a, na):
                    set(W[a * d + g, i], 0.0, W8)
                for f in range(d):
                    set(q, t[a, 0, i], m[0, f])
                    for n in range(1, d):
                        add(q, t[a, n, i], m[n, f])
                    for g in range(a, na):
                        fma(W[a * d + g, i], q, tg[g, f])
                addat(W[a * d + a, i], j, r)
        for a in range(d):
            r = dot(Sg[a], ONE)
            p[a] += r
            x -= B[b, a] * (r1[a, 0] + r)
        for i in range(NODES):
            o = d
            if node(i) == d:
                Fn[i, d] += x
            for a in range(d):
                if node(i) == a:
                    Fn[i, d] += r1[a, 0]
                if node(i) == d:
                    Fn[i, a] += r1[a, 0]
                for f in range(a, d):
                    r = dot(Sg[o], ONE)
                    if node(i) == a:
                        Fn[i, f] += r
                    if f > a and node(i) == f:
                        Fn[i, a] += r
                    o += 1
        for a in range(na):                                                     # elimination, every pivot positive at a minimum
            for j in range(NP):
                for g in range(a, d):
                    share(W[a * d + g], j, P[g])
                r = P[a, j]
                if not r > 1e-3 * TINY * T * h * W8[j]:
                    return -1.0
                r = 1.0 / sqrt(r)
                for g in range(a, d):
                    set(P[g], r, P[g])
                for i in range(NODES):
                    n = node(i)
                    for f in range(a, na):
                        if f > a or n > j:
                            x = -at(P[f], n)
                            for g in range(f, d):
                                add(W[f * d + g, i], x, P[g])
                    if n < nf:
                        add(Fn[i], -at(P[na], n), P[na])
                    if n == j:
                        for g in range(a, d):
                            set(W[a * d + g, i], 1.0, P[g])
                        W[a * d + a, i, j] = r                                  # (the pivot's inverse root)
        for a in range(na):
            for g in range(a, d):
                for i in range(NODES):
                    set(A[b, a, g, i], 1.0, W[a * d + g, i])
    for f in range(nf):
        share(Fn, f, F[f])
    for i in range(d + 1):                                                      # the stretch (positive at a minimum), then the multipliers
        for k in range(d + 1):
            Q[i, k] = F[d + i, d + k]
    if not Q[0, 0] > 0.0:
        return -1.0
    for i in range(d + 1):
        r = 1.0 / Q[i, i]
        Q[i, i] = 1.0
        for k in range(d + 1):
            Q[i, k] *= r
        for j in range(d + 1):
            if j != i:
                g = Q[j, i]
                Q[j, i] = 0.0
                for k in range(d + 1):
                    Q[j, k] -= g * Q[i, k]
    fall = F[nf - 1, nf - 1]
    for i in range(d + 1):
        s[i] = 0.0
        for k in range(d + 1):
            s[i] -= Q[i, k] * F[d + k, nf - 1]
        fall += F[d + i, nf - 1] * s[i]
    for k in range(d):                                                          # dT/dx_s after the step
        s[d + 1 + k] = p[k] + F[k, nf - 1]
        for i in range(d + 1):
            s[d + 1 + k] += F[k, d + i] * s[i]
    for k in range(d + 1):                                                      # F's variables along the ray
        y[d + k] = s[k]
    y[nf - 1] = 1.0
    for b in range(M):
        for a in range(na):
            for i in range(NODES):
                for g in range(a, d):
                    set(W[a * d + g, i], 1.0, A[b, a, g, i])
                SC[a, i] = dot(W[a * d + na, i], y)
        for a in range(na - 1, -1, -1):
            for j in range(NP - 1, -1, -1):
                i = place(j)
                P[a, j] = x = cast(-SC[a, i] * W[a * d + a, i, j], j)
                for f in range(a + 1):
                    for i in range(NODES):
                        SC[f, i] += W[f * d + a, i, j] * x
        tangents(D, e[b], l, t)
        for a in range(na):
            for i in range(NODES):
                z[b, a, i] = at(P[a], node(i))
        for k in range(d):
            x = 0.0
            for a in range(na):
                for i in range(NODES):
                    x += wn[i] * t[a, k, i] * z[b, a, i]
            y[k] += s[0] * (B[b + 1, k] - B[b, k]) + dt[b] * total(x)
    return abs(0.5 * fall)                                                      # (positive but for rounding)


@njit(**KW)
def turned(D, M, e, l, z, v):
    """ the unit vectors v = e / l turned by z in their tangent planes """
    d = len(D)
    t = local3(D[1:], D, QN)
    for b in range(M):
        tangents(D, e[b], l, t)
        for i in range(NODES):
            a = 0.0
            for k in range(d - 1):
                a += z[b, k, i] * z[b, k, i]
            a, r = sqrt(a), 0.0
            c, s = cos(a) / l, (sin(a) / a if a > 1e-8 else 1.0) / l
            for k in range(d):
                g = c * e[b, k, i]
                for m in range(d - 1):
                    g += s * z[b, m, i] * t[m, k, i]
                v[b, k, i] = g
                r += g * g
            for k in range(d):                                                  # (rounding errors of the length would grow from step to step)
                v[b, k, i] /= sqrt(r)


# ------------------------------------------------------------------------------------------------ one ray to its minimum
@njit(**KW)
def copy(u, v, M):
    for b in range(M):
        for k in range(u.shape[1]):
            nset(u[b, k], 1.0, v[b, k])


@njit(**KW)
def descend(PP, SP, BR, D, dt, u, M, xs, c, steps, tol, e, X, B, S, lam, A, F, z, s, Q, v):
    """ Newton on the directions u (in place), damped where T has no minimum or would grow, until the predicted fall is below
        tol T; returns T and the last predicted fall over T (1 where no undamped step was possible) """
    r2, T, t, l, damp, fall, it, tries, state = 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1, 0, 0
    for k in range(len(D)):
        r2 += c[k] * c[k]
    while True:                                                                 # state of u: 0 new, 1 back at the last good one (v), 2 as before
        if state < 2:
            l = path(D, dt, u, M, c, e, X, B)
            t = media(PP, SP, BR, D, dt, M, xs, c, l, X, S, lam)
        ok = state > 0
        if state == 0 and (it < 0 or fall < max(1e-10, ROUND) or t <= T * (1.0 + ROUND)):
            ok, T, damp, it, tries = True, t, damp / 8.0 if damp > 1e-3 else 0.0, it + 1, 0
        if ok:
            f = newton_step(D, dt, M, e, X, B, S, lam, T, l, damp, RHO * T / r2, A, F, z, s, Q) / T
            state = 2 if f < 0.0 else 0
            if state == 0:
                fall = 1.0 if damp > 0.0 else f
                if it == steps and not fall < tol:
                    return T, fall
                copy(v, u, M)
                turned(D, M, e, l, z, u)
                if fall < tol:                                                  # the last step: T and the slope at its end as predicted
                    for k in range(len(D)):
                        lam[k] += s[1 + k]
                    return T * (1.0 - fall), fall
        else:
            copy(u, v, M)
            state = 1
        if state > 0:
            damp, tries = max(4.0 * damp, 1e-2), tries + 1
            if tries == 16:
                return T, 1.0


@njit(**RAW)
def _place(y, l, xs, e, B, P, g, x):
    """ x: the point of a ray at y in [-1, 1] of a panel of length l, whose directions are e (d, 8) and which starts at xs + B """
    P[0], P[1] = 1.0, y
    for j in range(1, NP):
        P[j + 1] = ((2 * j + 1) * y * P[j] - j * P[j - 1]) / (j + 1)
    for a in range(NP):                                                         # the integral of the direction from the panel's start
        g[a] = 0.5 * (y + 1) * VI[0, a]
        for j in range(1, NP):
            g[a] += 0.5 * (P[j + 1] - P[j - 1]) / (2 * j + 1) * VI[j, a]
    for k in range(len(e)):                                                     # (x may be longer: 3 numbers also in 2-D)
        x[k] = xs[k] + B[k] + l * dot(g, e[k])


@njit(**KW)
def put(D, dt, u, cut, v, b, n):
    """ the panel u (d, p) of length dt as the panel n of v, b, or cut into the panels n and n + 1; returns the next free place """
    d, g = len(D), local2(D, Q8)
    if not cut:
        for k in range(d):
            nset(v[n, k], 1.0, u[k])
        b[n] = dt
        return n + 1
    for k in range(d):
        copy8(g[k], u[k])
    for m in range(2):
        for i in range(NODES):
            r = 0.0
            for k in range(d):
                t = dot(HALF[m, node(i)], g[k])
                v[n, k, i] = t
                r += t * t
            for k in range(d):
                v[n, k, i] /= sqrt(r)
        b[n] = 0.5 * dt
        n += 1
    return n


@njit(**KW)
def split(D, dt, u, S, M, tol, v, b):
    """ halves the panels that do not resolve the direction, or the slowness on the ray (S's last row), to tol T: judged by
        the squares of their last two Legendre numbers; returns the new count and the sum of these errors """
    d, n, mean, all_, g = len(D), 0, 0.0, 0.0, local1(Q8)
    o = S.shape[1] - 1
    for i in range(M):
        mean += 0.125 * dt[i] * npart(S[i, o], ONE)
    mean = total(mean)
    for i in range(M):
        r, g_ = 0.0, gather(S[i, o], g)
        for m in range(2):
            t = dot(TOP[m], g_) / mean
            r += t * t
        for k in range(d):
            g_ = gather(u[i, k], g)
            for m in range(2):
                t = dot(TOP[m], g_)
                r += t * t
        all_ += 0.5 * dt[i] * r
        n = put(D, dt[i], u[i], 0.5 * dt[i] * r > tol and n + 2 + (M - 1 - i) <= len(b), v, b, n)
    for i in range(n):
        dt[i] = b[i]
    copy(u, v, n)
    return n, all_


@njit(**KW)
def unseen(PP, SP, BR, D, dt, u, S, M, xs, c, tol, e, X, B, v, b):
    """ halves the panels between whose nodes the ray crosses something they do not see, such as a thin layer: judged by the slowness at
        nodes about one sample of the model apart, which must give the panel's part of T to 0.01 sqrt(tol) T. A formula can jump closer to a
        panel's ends than its nodes are (0.02 of its length): there the nodes' polynomial must give the slowness. Returns the new count and
        the sum of these errors """
    d, n, T, all_, o = len(D), 0, 0.0, 0.0, S.shape[1] - 1
    x, r, P, g, W, I, E, s = local1(Q3), local1(Q10), local1(Q10), local1(Q8), local2(Q19, Q8), ints2(Q3, Q6), local2(D, Q8), local1(Q8)
    l = path(D, dt, u, M, c, e, X, B)
    for i in range(M):
        T += dt[i] * dot(W8, gather(S[i, o], s))
    for i in range(M):
        f, p = 0.0, int(ceil(l * dt[i] / BR[len(BR) - 1]))
        copy8(s, S[i, o])
        if p > 1:
            for k in range(d):
                copy8(E[k], e[i, k])
            for j in range(p):
                for a in range(NODES):
                    _place(2.0 * (j + Y8[node(a)]) / p - 1.0, dt[i], xs, E, B[i], P, g, x)
                    f += W8[node(a)] * slowness(PP, SP, BR, D, x, r, W, I)
            f = dt[i] * abs(total(f) / p - dot(W8, s)) / T
        for m in range(2 if len(PP) == 1 else 0):
            for k in range(d):
                x[k] = xs[k] + B[i + m, k]
            t = -slowness(PP, SP, BR, D, x, r, W, I)
            for a in range(NP):
                for j in range(NP):
                    t += (1.0 if m or j % 2 == 0 else -1.0) * VI[j, a] * s[a]
            f += 0.02 * dt[i] * abs(t) / T
        all_ += f
        n = put(D, dt[i], u[i], f > 0.01 * sqrt(tol) and n + 2 + (M - 1 - i) <= len(b), v, b, n)
    for i in range(n):
        dt[i] = b[i]
    copy(u, v, n)
    return n, all_


@njit(**KW)
def ends(D, F, Q, lam, s, rho, E, H):
    """ E (2 d,) = dT, H (2 d, 2 d) = d2T with respect to (x_s, x_r), from the last step's matrices: the ray of the shifted end
        points minimizes the same quadratic form """
    d = len(D)
    for k in range(d):
        E[k], E[d + k] = s[d + 1 + k], -lam[k]
        for j in range(d):
            a, b = F[k, j], 0.0
            for i in range(d + 1):
                b += F[k, d + i] * Q[i, 1 + j]
                for m in range(d + 1):
                    a -= F[k, d + i] * Q[i, m] * F[j, d + m]
            H[k, j], H[k, d + j], H[d + j, k] = a, b, b
            H[d + k, d + j] = -Q[1 + k, 1 + j] - (rho if j == k else 0.0)


@njit(**KW)
def resolve(PP, SP, BR, D, dn, un, n, t, top, xs, c, steps, few, tol, e, X, B, S, lam, A, F, z, s, Q, v, bn):
    """ the ray of n panels, their lengths dn and directions un, to its minimum: `steps` Newton steps until the fall is below few T (few 0: it
        is there, with time t); if T is then below top, its panels halved, with more steps after it, until that changes T by less than tol
        (0: not at all). Returns T, the panels, the last predicted fall over T """
    fl, err, tries, i, low = 0.0, 0.0, 0, -1, max(tol, FLOOR)
    while True:
        if few > 0.0 or i >= 0:
            t, fl = descend(PP, SP, BR, D, dn, un, n, xs, c, steps, few, e, X, B, S, lam, A, F, z, s, Q, v)
        else:
            few = 1.0
        i += 1
        if i == 100 or not (tol > 0.0 and t < top):
            return t, n, max(fl, 1e-6) if i == 100 else fl
        m, err = split(D, dn, un, S, n, tol, v, bn)
        tries += not fl < few
        few = low if m == n else max(low, 1e-3 * err)
        if tries == TRIES:                                                      # (Newton does not always get there)
            return t, m, max(fl, err, LEFT)
        if m == n and i and fl < low:
            m, gap = unseen(PP, SP, BR, D, dn, un, S, n, xs, c, tol, e, X, B, v, bn)
            if m == n:
                return t, m, max(fl, err, 0.01 * gap)                          # (large where there was no room for more panels)
        n = m


@njit(**KW)
def directions(D, P, a, c, h, s, u):
    """ the unit vectors u (M, d, p) of the heading a (q, d - 1) along c on equal panels; h, s: scratch, see ray.shape """
    d, M, r, f, J = len(D), P.shape[1], length(D, c), local2(D, D), local2(D, D)
    across(D, c, r, f)
    for k in range(d):
        f[d - 1, k] = c[k] / r
    shape(P, D, a, h, s, J)
    for b in range(M):
        for i in range(NODES):
            n = node(i)
            for m in range(d):
                t = s[0, b, n] * f[d - 1, m]
                for j in range(d - 1):
                    t += s[1, b, n] * h[j, b, n] * f[j, m]
                u[b, m, i] = t


@njit(parallel=True, **KW)
def heads(D, P, XS, XR, A, U):
    """ the directions U (n K, M, d, 8) of the rays with headings A (n, K, q, d - 1) on M equal panels """
    d, K, M = len(D), A.shape[1], P.shape[1]
    for i in prange(len(A)):
        h, s = np.empty((d - 1, M, NP)), np.empty((4, M, NP))
        for k in range(K if np.any(XS[i] != XR[i]) else 0):
            directions(D, P, A[i, k], XR[i] - XS[i], h, s, U[i * K + k])


@njit(parallel=True, **KW)
def copies(D, C, start, panels, DT, U, ray, a, b, back, wave, w, D0, U0):
    """ starts for queries with x_r - x_s = C (n, d) on M equal parts of the rays found: the piece from a[i] to b[i] (fractions of its length, in
        reverse where back) of ray[i], which has panels[ray[i]] panels from start[ray[i]] on; if wave[i] = m > 0, set aside by w[i] sin(m pi t).
        D0 (n, M), U0 (n, M, d, 8): the panels' lengths and directions """
    d, M = len(D), D0.shape[1]
    for i in prange(len(ray)):
        o, n, j, t, V, P = start[ray[i]], panels[ray[i]], 0, 0.0, np.empty((M, d, NP)), np.empty(NP + 1)
        c, r, l = np.zeros(d), 0.0, 0.0
        for m in range(M):
            for g in range(NP):
                y = a[i] + (b[i] - a[i]) * (m + Y8[g]) / M
                while j < n - 1 and y > t + DT[o + j]:
                    t += DT[o + j]
                    j += 1
                z = 2.0 * (y - t) / DT[o + j] - 1.0
                P[0], P[1] = 1.0, z                                             # the direction's polynomial on the ray's panel
                for q in range(1, NP):
                    P[q + 1] = ((2 * q + 1) * z * P[q] - q * P[q - 1]) / (q + 1)
                for k in range(d):
                    s = 0.0
                    for q in range(NP):
                        for e in range(NP):
                            s += P[q] * VI[q, e] * U[o + j, k, e]
                    if back[i]:
                        V[M - 1 - m, k, NP - 1 - g] = -s
                    else:
                        V[m, k, g] = s
                    c[k] += W8[g] * s / M
        for k in range(d):
            r += C[i, k] ** 2
            l += c[k] ** 2
        l, T = sqrt(r / l), 0.0
        for m in range(M):
            D0[i, m] = 0.0
            for g in range(NP):
                s = wave[i] * np.pi * cos(wave[i] * np.pi * (m + Y8[g]) / M)
                r = 0.0
                for k in range(d):
                    V[m, k, g] = l * V[m, k, g] + s * w[i, k]
                    r += V[m, k, g] ** 2
                r = sqrt(r)
                D0[i, m] += W8[g] * r
                for k in range(d):
                    U0[i, m, k, g] = V[m, k, g] / r
            T += D0[i, m]
        r = 1.0
        for m in range(M):                                                      # (multiples of 2^-20: their sum is 1 in single precision, too)
            D0[i, m] = ceil(D0[i, m] / T * 1048576) / 1048576 if m < M - 1 else r
            r -= D0[i, m]


@njit(**KW)
def first(PP, SP, BR, D, xs, c, D0, U0, top, kh, pre, keep, tol, steps, E, H, dt, u, w):
    """ the first arrival at x_s + c from the rays D0 (K, M0), U0 (K, M0, d, 8) (changed): kh Newton steps for every one, then those within `pre` of
        the best one, and of the time `top` (without repetitions), to the minimum, panels halved until that changes T by less than tol.
        Returns T (infinity if it is not below top), the panels, the last predicted fall over T; the panels' lengths dt and directions u; dT and
        d2T into E, H. w: scratch """
    e, X, B, un, v, S, A, F, z, lam, Q, s, dn, bn = w
    d, K, M0, r, Tk, tk = len(D), len(U0), U0.shape[1], length(D, c), np.empty(len(U0)), np.empty(len(U0))
    if r == 0:                                                                  # x_r = x_s
        E[:], H[:] = np.nan, np.nan
        return 0.0, 0, 0.0
    for k in range(K):
        for b in range(M0):
            dn[b] = D0[k, b]
        Tk[k], fl = descend(PP, SP, BR, D, dn, U0[k], M0, xs, c, kh, 1e-8, e, X, B, S, lam, A, F, z, s, Q, v)
        if not Tk[k] < np.inf:
            Tk[k] = np.inf
    T, runs, M, fall = np.inf, 0, 0, 1.0
    best = min(np.min(Tk), top) if K else top
    for _ in range(K):
        k = np.argmin(Tk)
        if not (Tk[k] <= best * (1 + pre) and Tk[k] < np.inf):
            break
        Tk[k], n = np.inf, M0
        for b in range(M0):
            dn[b] = D0[k, b]
            for m in range(d):
                set(un[b, m], 1.0, U0[k, b, m])
        t, fl = descend(PP, SP, BR, D, dn, un, n, xs, c, steps, 1e-7, e, X, B, S, lam, A, F, z, s, Q, v)
        same = False
        for j in range(runs):                                                   # the same ray as an earlier one
            same = same or abs(t - tk[j]) < 1e-6 * t
        if same or t > min(T, top) * (1 + keep):
            continue
        tk[runs] = t
        runs += 1
        t, n, fl = resolve(PP, SP, BR, D, dn, un, n, t, np.inf, xs, c, steps, 0.0, tol, e, X, B, S, lam, A, F, z, s, Q, v, bn)
        if t < top and (t < T and fl < 1e-7 or not fall < 1e-7 and (fl < 1e-7 or t < T)):     # a ray at its minimum before any other
            T, M, fall = t, n, fl
            ends(D, F, Q, lam, s, RHO * t / (r * r), E, H)
            for b in range(n):
                dt[b] = dn[b]
                for m in range(d):
                    set(u[b, m], 1.0, un[b, m])
    return T, M, fall


@njit(**KW)
def scratch(D, M1):
    """ e, X, B, un, v, S, A, F, z, lam, Q, s, dn, bn for rays of up to M1 panels """
    d = len(D)
    return (np.empty((M1, d, NP)), np.empty((M1, d, NP)), np.empty((M1 + 1, d)), np.empty((M1, d, NP)), np.empty((M1, d, NP)),
            np.empty((M1, d + d * (d + 1) // 2 + 1, NP)), np.empty((M1, d - 1, d, NP, 8)), np.empty((8, 8)),
            np.empty((M1, d - 1, NP)), np.empty(d), np.empty((d + 1, d + 1)), np.empty(2 * d + 1), np.empty(M1), np.empty(M1))


@njit(parallel=True, **KW)
def solve(PP, SP, BR, D, XS, XR, o, D0, U0, kh, pre, keep, steps, tol, M1, T, E, H, fall, Mo, DT, U):
    """ `first` for every query i, from the rays o[i] .. o[i + 1] - 1 of D0, U0. T: in, the times to beat. M1: the most panels.  E (n, 2 d) = dT,
        H (n, 2 d, 2 d) = d2T with respect to (x_s, x_r); fall (n,): the last step's, over T; DT, U (n or 0, ..): the Mo[i] panels'
        lengths and directions """
    d = len(D)
    for i in prange(len(XR)):
        k, dt, u = slice(o[i], o[i + 1]), np.empty(M1), np.empty((M1, d, NP))
        T[i], Mo[i], fall[i] = first(PP, SP, BR, D, XS[i], XR[i] - XS[i], D0[k], U0[k], T[i], kh, pre, keep, tol, steps, E[i], H[i], dt, u, scratch(D, M1))
        if len(U):
            DT[i, :Mo[i]], U[i, :Mo[i]] = dt[:Mo[i]], u[:Mo[i]]


@njit(parallel=True, **KW)
def carry(D, Z, T, E, H, J, tried, out):
    """ out (n,): the neighbour of query i whose ray promises the earliest arrival, before T[i], as its place in J[i]; -1: none.
        A neighbour's traveltime is carried to the query by its first and second derivatives E, H. Z (n, 2 d): the queries (x_s, x_r); J (n, k): the
        neighbours, j + n for the reversed ray of j; tried (n, k): the neighbours' times when they were tried last """
    d, (n, k) = len(D), J.shape
    for i in prange(n):
        best, out[i], y = T[i] * (1 - 1e-5), -1, np.empty(2 * d)
        for m in range(k):
            j, o = J[i, m] % n, d * (J[i, m] // n)                              # o: the ends' places in the neighbour's arrays
            if not T[j] < tried[i, m]:
                continue
            p, g, h, own = 0.0, 0.0, 0.0, 0.0
            for a in range(2 * d):
                y[a] = Z[i, a] - Z[j, (a + o) % (2 * d)]
            for a in range(2 * d):
                u = (a + o) % (2 * d)
                p += E[j, u] * y[a]
                g += E[i, a] * y[a]
                for b in range(2 * d):
                    q = y[a] * H[j, u, (b + o) % (2 * d)] * y[b]
                    h += q
                    own += y[a] * H[i, a, b] * y[b] - q
            t = T[j] + p + 0.5 * h
            own = T[i] - T[j] - 0.5 * (p + g) + own / 12                        # about 0 if both are on one branch
            if t < best and not abs(own) <= 0.1 * (T[i] - t):                   # (nan: no ray of its own)
                best, out[i] = t, m


@njit(parallel=True, **KW)
def again(PP, SP, BR, D, XS, XR, back, start, panels, DT0, U0, steps, tol, M1, T, E, H, fall, Mo, DT, U):
    """ rays from XS to XR (n, d) started from other queries' rays, which have panels[i] panels from start[i] on of DT0, U0 (back[i]: in reverse).
        T (n,): in, the times to beat; out, the new ones, or infinity (and fall 1); the rest as in `solve` """
    d = len(D)
    for i in prange(len(XR)):
        w = scratch(D, M1)
        e, X, B, un, v, S, A, F, z, lam, Q, s, dn, bn = w
        n, c, ok, r = panels[i], XR[i] - XS[i], T[i], 0.0
        if n == 0:                                                              # x_r = x_s
            T[i], Mo[i], fall[i], E[i], H[i] = 0.0, 0, 0.0, np.nan, np.nan
            continue
        for b in range(n):
            o = start[i] + (n - 1 - b if back[i] else b)
            dn[b] = DT0[o]
            for k in range(d):
                for j in range(NP):
                    un[b, k, j] = -U0[o, k, NP - 1 - j] if back[i] else U0[o, k, j]
        t, n, fl = resolve(PP, SP, BR, D, dn, un, n, 0.0, ok, XS[i], c, steps, 1e-7, tol, e, X, B, S, lam, A, F, z, s, Q, v, bn)
        T[i], fall[i] = np.inf, 1.0
        if t < ok:
            for k in range(d):
                r += c[k] * c[k]
            ends(D, F, Q, lam, s, RHO * t / r, E[i], H[i])
            T[i], Mo[i], fall[i] = t, n, fl
            DT[i, :n], U[i, :n] = dn[:n], un[:n]


class Solver:
    """ `solve` and `again` for the arrays of a block of queries: T, dT, d2T, the last falls, the numbers of panels, and the panels one
        after the other (keep). core.gpu.Solver: the same on the GPU. most: the panels of a ray """
    BLOCK = 2048                                                                # queries in one call (their panels take memory)

    def __init__(self, heads, most):
        self.args, self.most = (*heads.args, heads.D), most

    def _run(self, kernel, XS, XR, args, T, keep):
        n, d = XR.shape
        out = T.copy(), np.empty((n, 2 * d)), np.empty((n, 2 * d, 2 * d)), np.empty(n), np.zeros(n, np.int64)
        DT, U = (np.empty((n if keep else 0, self.most, *s)) for s in ((), (d, NP)))
        kernel(*self.args, XS, XR, *args, self.most, *out, DT, U)
        used = np.arange(self.most) < out[-1][:len(DT), None]
        return *out, DT[used], U[used]

    def solve(self, XS, XR, *args):
        return self._run(solve, XS, XR, args[:-2], *args[-2:])

    def again(self, XS, XR, *args):
        return self._run(again, XS, XR, args[:-2], *args[-2:])


# ------------------------------------------------------------------------------------------------ along the ray
# rays one after the other: ray q has the panels first[q] .. first[q + 1] - 1 of DT (their lengths) and U (.., d, 8) (their directions)
@njit(parallel=True, **KW)
def points(D, XS, XR, first, DT, U, t, out):
    """ out (n, len(t), d): the points of the rays at the fractions t of their lengths """
    d = len(D)
    for q in prange(len(XR)):
        o, m = first[q], first[q + 1] - first[q]
        e, X, B, P, g = np.empty((m, d, NP)), np.empty((m, d, NP)), np.empty((m + 1, d)), np.empty(NP + 1), np.empty(NP)
        if m == 0:
            out[q] = XS[q]
            continue
        path(D, DT[o:], U[o:], m, XR[q] - XS[q], e, X, B)
        for i in range(len(t)):
            b, s = 0, t[i]
            while b < m - 1 and s > DT[o + b]:
                s -= DT[o + b]
                b += 1
            _place(2 * s / DT[o + b] - 1, DT[o + b], XS[q], e[b], B[b], P, g, out[q, i])


@njit(parallel=True, **KW)
def nodes(PP, SP, D, XS, XR, first, DT, U, h, start, X, W):
    """ the nodes X (pieces, 8, d) of the rays, their panels cut into pieces not longer than h, and W (pieces, 8) = dT / dv there: a small
        change dv of the velocity changes T by the sum of W dv over the ray. With X empty: only start[q + 1] = the pieces of ray q; else ray
        q's go from start[q] on """
    d, BR = len(D), np.zeros(1)
    for q in prange(len(XR)):
        o, m, n = first[q], first[q + 1] - first[q], start[q]
        e, Y, B, r = np.empty((m, d, NP)), np.empty((m, d, NP)), np.empty((m + 1, d)), local1(Q10)
        A, I, P, g = local2(Q19, Q8), ints2(Q3, Q6), np.empty(NP + 1), np.empty(NP)
        l = path(D, DT[o:], U[o:], m, XR[q] - XS[q], e, Y, B) if m else 0.0
        if len(X) == 0:
            n = 0
        for b in range(m):
            p = max(int(np.ceil(l * DT[o + b] / h)), 1)
            if len(X):
                for j in range(p):
                    for i in range(NP):
                        x = X[n + j, i]
                        _place(2 * (j + Y8[i]) / p - 1, DT[o + b], XS[q], e[b], B[b], P, g, x)
                        s = slowness(PP, SP, BR, D, x, r, A, I)
                        W[n + j, i] = -l * DT[o + b] / p * W8[i] * s * s
            n += p
        if len(X) == 0:
            start[q + 1] = n


@njit(**KW)
def _row(SP, Q, D, cols, X, W, key, val):
    """ the sum over a ray's nodes of W times the spline's weights, by coefficient, in a hash table; returns their number """
    d, q, n, size = len(D), len(Q), 0, len(key)
    A, I = local2(Q19, Q8), ints2(Q3, Q6)
    for b in range(len(X)):
        for i in range(NP):
            for k in range(d):
                axis(SP, Q, k, X[b, i, k], A, I)
            for j in range(q ** d):
                g, o, z = W[b, i], 0, j
                for k in range(d):
                    a = z % q
                    z //= q
                    g *= A[3 * k, a]
                    o = o * cols[k] + I[k, a]
                h = (o * 2654435761) % size
                while key[h] != o and key[h] >= 0:
                    h = (h + 1) % size
                if key[h] < 0:
                    key[h], val[h] = o, 0.0
                    n += 1
                val[h] += g
    return n


@njit(parallel=True, **KW)
def rows(SP, Q, D, cols, first, X, W, start, index, value):
    """ the sparse rows dT / d(coefficient of the spline) of the rays with nodes X, W. With index empty: only start[i + 1] = the length of
        row i; else index, value from start[i] on """
    top = 1
    for k in range(len(D)):
        top *= cols[k]
    for i in prange(len(first) - 1):
        o, m, size = first[i], first[i + 1] - first[i], 64
        while size < 2 * m * NP * len(Q) ** len(D) and size < 2 * top:
            size *= 2
        key, val = np.full(size, -1), np.empty(size)
        n = _row(SP, Q, D, cols, X[o:o + m], W[o:o + m], key, val)
        if len(index) == 0:
            start[i + 1] = n
        else:
            o = start[i]
            for h in range(size):
                if key[h] >= 0:
                    index[o], value[o] = key[h], val[h]
                    o += 1
