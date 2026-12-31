"""
The slowness n = 1 / v and its first and second derivatives at a point, in 2-D and 3-D: a tensor B-spline of gridded samples
(cubic or quintic), or a formula (fnes.formula), and the walls at the edges of the box (n grows steeply beyond them).
    (PP, SP), BR = tables(medium), edges(medium)
D: a tuple of length d (its length is a constant of the compiled code).
"""
import numpy as np
from .vec import njit, prange, set, add, dot, local1, local2, local3, ints2, formula, floor

# LLVM's fast arithmetic without its assumption that no number is NaN or infinite: tests that must reject those rely on it
FM = {'nsz', 'arcp', 'contract', 'afn', 'reassoc'}
KW = dict(cache=True, fastmath=FM, error_model='numpy')
RAW = dict(KW, _nrt=False)                                          # no reference counts: for functions that allocate nothing
Q3, Q4, Q6, Q8, Q10, Q19 = ((0,) * k for k in (3, 4, 6, 8, 10, 19))  # lengths known to the compiler
FAR = 2 ** 40                                                       # cells: farther points (of rejected trial steps) are clamped
POLY = 32                                                           # SP: the weights' polynomials start here
WALL = 2                                                            # BR: the axes' blocks (lower edge, upper edge, wall?, wall?, 1 / width); at the end four samples' length


def own(x):
    """ x as the kernels take it: contiguous, writable, of float64 (they would compile again for another kind of array) """
    return np.require(x, float, 'CAW')


# ------------------------------------------------------------------------------------------------ the tables
def tables(med):
    """ (PP, SP) of a medium. Grid: PP the spline's coefficients, the last axis along the rows (8 numbers longer);
        SP[0] the weights per axis q, SP[1] the length of axis 1, SP[8 + 8 k:] of axis k: samples, how the index continues beyond
        the edges, padding below, above, origin, 1 / spacing, and from SP[POLY] on the weights' polynomials and their
        derivatives', in rows of 8. Formula: PP one number, SP its own table """
    if hasattr(med, 'table'):
        return np.zeros((1, 1)), med.table()
    q, SP = med.order + 1, np.zeros(POLY + 144)
    SP[0], SP[1] = q, med.c.shape[1]
    for k in range(med.dim):
        SP[8 + 8 * k:14 + 8 * k] = med.n[k], med.index_mode(k), *med.pad[k], med.origin[k], 1 / med.h[k]
    for m in range(3):
        W = np.zeros((6, 8))
        W[:q - m, :q] = med.C[m]
        SP[POLY + 48 * m:POLY + 48 * (m + 1)] = W.ravel()
    c = med.c.reshape(-1, med.c.shape[-1])
    return np.concatenate([c, np.zeros((len(c), 8))], 1), SP


def edges(med):
    """ BR of a medium: its walls, where the slowness grows by ten times its largest value within three cells. A formula goes on beyond the
        box; walls ten of its diagonals away keep the rays from getting lost there """
    d, lo, hi, walls, v = med.dim, np.array(med.xmin, float), np.array(med.xmax, float), np.array(med.walls()), getattr(med, 'V', None)
    h, BR = np.broadcast_to(getattr(med, 'h', (hi - lo) / 240), d), np.zeros(WALL + 5 * d + 1)
    BR[-1] = 4 * np.min(h)
    if v is None:
        v = med.v(np.stack(np.meshgrid(*[np.linspace(a, b, 65) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, d))
        far = np.where(walls, 0, 10 * np.linalg.norm(hi - lo))
        lo, hi, walls = lo - far[0], hi + far[1], walls | True
    if np.any(walls):
        BR[0], BR[1] = 1, 10 / np.min(v)
        for k in range(d):
            BR[WALL + 5 * k:WALL + 5 * k + 5] = lo[k], hi[k], walls[0][k], walls[1][k], 1 / (3 * h[k])
    return BR


# ------------------------------------------------------------------------------------------------ the spline
@njit(**RAW)
def axis(SP, Q, k, x, W, I):
    """ axis k at x: the weights W[3 k], their first and second derivatives W[3 k + 1], W[3 k + 2], the samples I[k] """
    q, o, p = len(Q), 8 + 8 * k, POLY
    n, mode, a, b, h, g = int(SP[o]), int(SP[o + 1]), int(SP[o + 2]), int(SP[o + 3]), SP[o + 5], 1.0
    u = (x - SP[o + 4]) * h
    f = floor(u)
    if abs(f) < FAR:
        i, t = int(f), u - f
    else:
        i, t = (FAR if u > 0.0 else -FAR), 0.0
    for m in range(3):
        set(W[3 * k + m], g, SP[p + 8 * (q - m - 1):])
        for e in range(q - m - 2, -1, -1):
            set(W[3 * k + m], t, W[3 * k + m])
            add(W[3 * k + m], g, SP[p + 8 * e:])
        g *= h
        p += 48
    i -= (q - 2) // 2
    if i >= 0 and i + q <= n:
        for j in range(q):
            I[k, j] = i + a + j
        return
    for j in range(q):                                                          # 0: mirrored at both edges, 1: at the lower, 2: upper
        c = i + j
        if mode == 0:
            c = c % (2 * (n - 1))
            c = 2 * (n - 1) - c if c > n - 1 else c
        elif mode == 1:
            c = min(abs(c), n - 1 + b)
        elif mode == 2:
            c = max(n - 1 - abs(n - 1 - c), -a)
        else:
            c = min(max(c, -a), n - 1 + b)
        I[k, j] = c + a


@njit(**RAW)
def spline(PP, SP, Q, D, x, want, W, I):
    """ on the samples of the last axis, whose weights are W[3 (d - 1):]: v and its derivatives along the other axes, W[9:]: 2-D of
        order 0, 1, 2; 3-D (0 0), (0 1), (0 2), (1 0), (1 1), (2 0) (want, a tuple: of length 1 for v alone, else 3) """
    q, w, d, R, E, L = len(Q), len(want), len(D), 9, 15, W[18]
    for k in range(d):
        axis(SP, Q, k, x[k], W, I)
    J = I[d - 1]
    row, n1 = J[q - 1] - J[0] == q - 1, int(SP[1])                              # row: the samples follow one another
    for o in range(w * (w + 1) // 2 if d == 3 else w):
        set(W[R + o], 0.0, W[0])
    set(L, 0.0, W[0])
    for a in range(q):
        if d == 2:
            if row:
                for m in range(w):
                    add(W[R + m], W[m, a], PP[I[0, a], J[0]:])
            else:
                for c in range(q):
                    L[c] = PP[I[0, a], J[c]]
                for m in range(w):
                    add(W[R + m], W[m, a], L)
        else:
            for m in range(w):
                set(W[E + m], 0.0, W[0])
            for b in range(q):
                n = I[0, a] * n1 + I[1, b]
                if row:
                    for m in range(w):
                        add(W[E + m], W[3 + m, b], PP[n, J[0]:])
                else:
                    for c in range(q):
                        L[c] = PP[n, J[c]]
                    for m in range(w):
                        add(W[E + m], W[3 + m, b], L)
            o = R
            for m in range(w):
                for k in range(w - m):
                    add(W[o], W[m, a], W[E + k])
                    o += 1


# ------------------------------------------------------------------------------------------------ the slowness
@njit(**RAW)
def slowness(PP, SP, BR, D, x, r, W, I):
    """ n at x; r (10,), W (19, 8), I (3, 6): scratch """
    d = len(D)
    if len(PP) == 1:
        formula(D, SP, x, r, 2)
        n = 1.0 / r[0] if r[0] > 0.0 else 1e30                                  # (no way through where there is no velocity)
    else:
        if SP[0] == 6.0:
            spline(PP, SP, Q6, D, x, D[:1], W, I)
        else:
            spline(PP, SP, Q4, D, x, D[:1], W, I)
        n = 1.0 / dot(W[3 * d - 3], W[9])
    if BR[0] != 0.0:
        for k in range(d):
            o = WALL + 5 * k
            t = max(max((BR[o] - x[k]) * BR[o + 2], (x[k] - BR[o + 1]) * BR[o + 3]), 0.0) * BR[o + 4]
            n += BR[1] * t * t * t * t
    return n


@njit(**RAW)
def medium(PP, SP, BR, D, x, r, W, I):
    """ r (10,): n, its gradient (d), its second derivatives (upper triangle, row by row) """
    d = len(D)
    if len(PP) == 1:
        formula(D, SP, x, r, 0)
        if not r[0] > 0.0:
            r[0] = 1e-30
            for k in range(1, 10):
                r[k] = 0.0
    else:
        if SP[0] == 6.0:
            spline(PP, SP, Q6, D, x, Q3, W, I)
        else:
            spline(PP, SP, Q4, D, x, Q3, W, I)
        if d == 2:
            r[0], r[1], r[2] = dot(W[3], W[9]), dot(W[3], W[10]), dot(W[4], W[9])
            r[3], r[4], r[5] = dot(W[3], W[11]), dot(W[4], W[10]), dot(W[5], W[9])
        else:
            r[0], r[1], r[2], r[3] = dot(W[6], W[9]), dot(W[6], W[12]), dot(W[6], W[10]), dot(W[7], W[9])
            r[4], r[5], r[6] = dot(W[6], W[14]), dot(W[6], W[13]), dot(W[7], W[12])
            r[7], r[8], r[9] = dot(W[6], W[11]), dot(W[7], W[10]), dot(W[8], W[9])
    inverse(D, r)
    if BR[0] != 0.0:
        i = 1 + d
        for k in range(d):
            o = WALL + 5 * k
            a, b = (BR[o] - x[k]) * BR[o + 2], (x[k] - BR[o + 1]) * BR[o + 3]
            t = max(max(a, b), 0.0) * BR[o + 4]
            g = BR[1] * t * t
            r[0] += g * t * t
            r[1 + k] += 4.0 * g * t * (BR[o + 4] if b > a else -BR[o + 4])
            r[i] += 12.0 * g * BR[o + 4] * BR[o + 4]
            i += d - k


@njit(**RAW)
def inverse(D, r):
    """ v, its gradient and second derivatives -> the same of 1 / v (and back) """
    d, n, o = len(D), 1.0 / r[0], 1 + len(D)
    n2 = n * n
    for i in range(d):
        for j in range(i, d):
            r[o] = (2.0 * r[1 + i] * r[1 + j] * n - r[o]) * n2
            o += 1
    r[0] = n
    for i in range(d):
        r[1 + i] *= -n2


@njit(parallel=True, **KW)
def velocity(PP, SP, D, X, out):
    """ out (n, 1): v at X (n, d), or (n, 1 + d + d (d + 1) / 2): with its derivatives """
    BR = np.zeros(1)
    for i in prange(len(X)):
        r, W, I = local1(Q10), local2(Q19, Q8), ints2(Q3, Q6)
        if out.shape[1] == 1:
            out[i, 0] = 1.0 / slowness(PP, SP, BR, D, X[i], r, W, I)
        else:
            medium(PP, SP, BR, D, X[i], r, W, I)
            inverse(D, r)
            for k in range(out.shape[1]):
                out[i, k] = r[k]
