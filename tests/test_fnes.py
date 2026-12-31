"""
The test suite: closed-form traveltimes, derivatives against differences, rays, sensitivities, walls, saving, messages.
    pytest tests/          or without pytest  python tests/test_fnes.py [parts of the tests' names]
"""
import functools
import itertools
import os
import sys
import tempfile
import time
import warnings
import numpy as np
import fnes

DIMS = 2, 3


def cases(*lists):
    """ decorator: the test for every combination """
    def wrap(f):
        @functools.wraps(f)
        def test():
            for c in itertools.product(*lists):
                t = time.time()
                try:
                    f(*c)
                except Exception as e:
                    raise AssertionError(f'{f.__name__}{c}') from e
                print(f'    {f.__name__}{c} {time.time() - t:.1f} s', flush=True)
        del test.__wrapped__                                       # pytest would look for its arguments
        return test
    return wrap


def raises(word, f):
    try:
        f()
    except ValueError as e:
        assert word in str(e), e
    else:
        raise AssertionError(f'no error about {word!r}')


def warns(word, f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = f()
    assert any(word in str(x.message) for x in w), f'no warning about {word!r}'
    return out


@functools.lru_cache(None)
def solver(model, d, pairs=False, heads=2):
    """ a trained solver; the source of `one source` is (0.2, .., 0.2) """
    lo, hi = [0.0] * d, [1.0] * d
    z, r2 = 'xyz'[d - 1], ' + '.join(f'({c} - 0.5)^2' for c in 'xyz'[:d])
    if model == 'linear':
        m = fnes.Formula(f'1.5 + g * {z}', lo, hi, dict(g=1.0))
    elif model == 'fisheye':
        m = fnes.Formula(f'2 * (1 + ({r2}))', lo, hi)
    elif model == 'body':
        m = fnes.Formula(f'2 - a * exp(-({r2}) / (2 * s^2))', lo, hi, dict(a=0.8, s=0.15))
    elif model == 'grid':
        m = fnes.Grid(1.5 + np.indices((21,) * d)[-1] / 20, lo, hi)
    elif model == 'slow':
        u = np.stack(np.meshgrid(*[np.linspace(0, 1, 41)] * d, indexing='ij'))
        m = fnes.Grid(2 - 1.4 * np.exp(-np.sum((u - 0.55) ** 2, 0) / 0.03), lo, hi)
    elif model == 'cubic':
        u = np.stack(np.meshgrid(*[np.linspace(0, 1, 33)] * d, indexing='ij'))
        m = fnes.Grid(2 - 0.5 * np.exp(-np.sum((u - 0.6) ** 2, 0) / 0.08), lo, hi, order=3)
    return fnes.FNES(m, None if pairs else [0.2] * d, heads=heads).fit(n_train=1000, progress=False, device='cpu')


def queries(s, n=200, seed=1):
    X = s.medium.sample(n, s.xs, seed)
    return X, (X[:, :s.dim] if s.xs is None else np.broadcast_to(s.xs, X.shape)), X[:, -s.dim:]


def t_linear(a, b, g=1.0):
    x = g * g * np.sum((a - b) ** 2, 1) / (2 * (1.5 + g * a[:, -1]) * (1.5 + g * b[:, -1]))
    return np.log1p(x + np.sqrt(x * (x + 2))) / g                                           # arccosh(1 + x)


def t_fisheye(a, b):
    """ the angle between the two points on the sphere whose stereographic projection the medium is """
    up = lambda x: np.column_stack([2 * (x - 0.5), 1 - np.sum((x - 0.5) ** 2, 1)]) / (1 + np.sum((x - 0.5) ** 2, 1))[:, None]
    return np.arcsin(np.linalg.norm(up(a) - up(b), axis=1) / 2) / 2


def differences(f, X, h):
    """ df / dX by central differences of fourth order, the last axis over the columns of X """
    e = h * np.eye(X.shape[1])
    return np.stack([(8 * (f(X + e[k]) - f(X - e[k])) - f(X + 2 * e[k]) + f(X - 2 * e[k])) / (12 * h) for k in range(X.shape[1])], -1)


@cases(('linear', 'fisheye', 'grid'), DIMS, (False, True))
def test_closed_form(model, d, pairs):
    """ T to rounding, its first and second derivatives with respect to both ends """
    s, t = solver(model, d, pairs), t_fisheye if model == 'fisheye' else t_linear
    X, a, b = queries(s)
    r = s.solve(X)
    if model == 'grid':                                                                     # its walls stop the rays that would leave at the top
        X = X[np.max(r.rays(21)[..., -1], 1) < 0.97]
        r, a, b = s.solve(X), *s.heads.ends(X)
    assert np.all(r.converged) and len(X) > 100 and np.max(np.abs(r.T / t(a, b) - 1)) < 1e-13
    f, Z, far = lambda Z: t(Z[:, :d], Z[:, d:]), np.column_stack([a, b]), np.linalg.norm(a - b, axis=1) > 0.2      # (for the differences)
    assert np.max(np.abs(r.dT - differences(f, Z, 1e-3))[far]) < 1e-7
    assert np.max(np.abs(r.d2T - differences(lambda Z: differences(f, Z, 1e-3), Z, 1e-3))[far]) < 1e-5


@cases(('body', 'cubic'), DIMS, (False, True))
def test_derivatives(model, d, pairs):
    """ a model with several arrivals: the eikonal equation, and all derivatives against differences of T and dT where no other arrival
        is near. At a small tol: else the integration error of T enters its differences """
    s = solver(model, d, pairs, 4)
    X = queries(s, 220)[0]
    X = X[np.all(np.abs(X - 0.5) < 0.497, 1)]                                                 # (the differences stay in the box)
    r = s.solve(X, tol=1e-20)
    a, b = r.xs, r.xr
    assert np.all(r.converged)
    assert np.max(r.residual) < 1e-5
    for k, x in enumerate((a, b)):                                                          # the eikonal equation and its derivatives, exactly
        (v, dv, _), g = s.medium.vgh(x), r.dT[:, k * d:k * d + d]
        H = np.einsum('nij,ni->nj', r.d2T[:, k * d:k * d + d], g)
        H[:, k * d:k * d + d] += dv / v[:, None] ** 3
        assert np.max(np.abs(np.linalg.norm(g, axis=1) * v - 1)) < 1e-14 and np.max(np.abs(H)) < 1e-13 * np.max(np.abs(r.d2T))
    assert np.quantile(np.max(np.abs(s.solve(X).dT - r.dT), 1), 0.9) < 3e-7                  # the default tol
    D = differences(lambda Y: s.solve(Y, tol=1e-20).T, X, 1e-3)
    assert np.quantile(np.max(np.abs(D - r.dT[:, -X.shape[1]:]), 1), 0.9) < 1e-8
    D = differences(lambda Y: s.solve(Y, tol=1e-20).dT, X, 1e-3)
    e = np.max(np.abs(D - r.d2T[:, :, -X.shape[1]:]), (1, 2)) / np.max(np.abs(r.d2T), (1, 2))
    assert np.quantile(e, 0.9) < 1e-5
    assert np.max(np.abs(r.d2T - r.d2T.transpose(0, 2, 1))) < 1e-9 * np.max(np.abs(r.d2T))


@cases(DIMS)
def test_reciprocity(d):
    """ a pair and its reverse are one computation: the same T and derivatives, bit for bit, and the same ray, also in a rough model, with and
        without the other queries' rays, and in one call (on the GPU, there nearly: which rays it takes together matters a little) """
    rough = fnes.Grid(np.random.default_rng(3).uniform(1, 3, (13,) * d), [0.0] * d, [1.0] * d)
    for s in solver('body', d, True, 4), fnes.FNES(rough, heads=4).fit(n_train=1000, iters=10, progress=False, device='cpu'):
        X = queries(s)[0]
        X[0, d:], X[1, d - 1] = X[0, :d], X[1, -1]                                           # no way to go, and two ends at one depth
        for kw in [dict(k, device='cpu') for k in ({}, dict(neighbours=0), dict(thorough=True))]:
            a, b = s.solve(X, **kw), s.solve(np.roll(X, d, 1), **kw)
            assert np.array_equal(a.T, b.T) and np.array_equal(a.dT, np.roll(b.dT, d, 1), True)
            assert np.array_equal(a.d2T, np.roll(b.d2T, (d, d), (1, 2)), True)
            assert np.array_equal(a.xs, X[:, :d]) and np.array_equal(a.xr, X[:, d:]) and np.max(np.abs(a.rays(7) - b.rays(7)[:, ::-1])) < 1e-12
            c = s.solve(np.concatenate([X, np.roll(X, d, 1)]), **kw).T
            assert np.array_equal(c[:len(X)], c[len(X):])
        assert s.heads.degree == {2: 3, 3: 2}[d] and np.allclose(a.frechet() @ s.medium.V.ravel() if s.medium is rough else -a.T, -a.T, rtol=1e-6)


@cases(DIMS, ('one source', 'pairs', 'pairs, thorough'))
def test_neighbours(d, mode):
    """ starts from other queries' rays, where one head misses first arrivals (in 2-D; in 3-D it bends around the slow body on all sides): never a
        later time, the rays belong to their times; pairs stay reciprocal; and thorough finds the first arrival of one pair in a call, too """
    pairs, thorough = mode != 'one source', mode == 'pairs, thorough'
    s = solver('slow', d, pairs, 1)
    X = queries(s, 1000)[0]
    a, b = s.solve(X, neighbours=0), s.solve(X, thorough=thorough)
    better = b.T < a.T * (1 - 1e-9)
    print(f'    {np.sum(better)} of {len(X)} earlier, by up to {np.max(1 - b.T / a.T):.1%}')
    assert np.all(b.converged) and np.all(b.T <= a.T * (1 + 1e-9)) and (np.any(better) or d == 3) and np.allclose(b.frechet() @ s.medium.V.ravel(), -b.T, rtol=1e-8)
    P = b.rays(3)
    assert np.max(np.abs(P[:, 0] - b.xs)) < 1e-14 and np.max(np.abs(P[:, -1] - b.xr)) < 1e-13
    assert np.max(b.residual) < 1e-5
    if pairs:
        c = s.solve(np.concatenate([X, np.roll(X, d, 1)]), thorough=thorough).T
        assert np.max(np.abs(c[:len(X)] / c[len(X):] - 1)) < 1e-9 and np.all(c[:len(X)] <= a.T * (1 + 1e-9))
    if thorough:
        assert np.all(b.T <= s.solve(X).T * (1 + 1e-9)) and np.all(s.solve(X[:50], thorough=True, neighbours=0).T <= a.T[:50] * (1 + 1e-9))
        assert np.all([s.solve(X[i], thorough=True).T[0] < b.T[i] * (1 + 1e-9) for i in np.flatnonzero(better)[:20]])


@cases((False, True), (False, True))
def test_no_ray(pairs, thorough):
    """ queries for which the heads give no ray (none does for the first three here): they take one from the others, or have no result """
    if thorough and not pairs:
        return
    s = solver('body', 2, pairs, 2)
    X, rays = queries(s)[0], s.heads.rays

    def lost(X, M):
        o, D, U = rays(X, M)
        U[:o[3]] = np.nan
        return o, D, U
    a, s.heads.rays = s.solve(X), lost
    try:
        b, c = s.solve(X, neighbours=0), s.solve(X, thorough=thorough)
    finally:
        del s.heads.rays
    assert np.all(b.T[:3] == np.inf) and not np.any(b.converged[:3]) and np.all(b.converged[3:])
    assert np.all(c.converged) and np.max(np.abs(c.T / a.T - 1)) < 1e-9
    from fnes.core.sweep import Solver                                                       # no ray below the time to beat: said in every output
    T, _, _, fall, M, *_ = Solver(s.heads, 64).again(a.xs, a.xr, np.zeros(len(X), bool), a.first[:-1], np.diff(a.first), a.DT, a.U, 40, 1e-14, 0 * a.T, True)
    assert np.all(T == np.inf) and np.all(fall == 1) and not np.any(M)


@cases(DIMS)
def test_rough_model(d):
    """ T is the integral of 1 / v along its ray: over several hundred cells, and after many starts from the ray itself """
    import fnes.solver as S
    n = (601, 31) if d == 2 else (201, 11, 11)
    y = np.linspace(-1, 1, n[-1])
    V = 3 - 1.5 * sum(y.reshape([-1 if j == k else 1 for j in range(d)]) ** 2 for k in range(1, d)) / (d - 1)          # rays keep off the walls
    m = fnes.Grid(V + np.random.default_rng(0).uniform(-0.2, 0.2, n), [0.0] * d, [20.0] + [1.0] * (d - 1), smooth=False)
    s = fnes.FNES(m, [0.1] + [0.5] * (d - 1), heads=2).fit(n_train=300, iters=5, progress=False, device='cpu')
    X = m.sample(100, s.xs, 1)
    integral = lambda r: -(r.frechet() @ m.V.ravel())
    r = s.solve(X)
    print(f'    up to {np.max(np.diff(r.first))} panels, T / integral - 1 up to {np.max(np.abs(r.T / integral(r) - 1)):.1e}')
    assert np.all(r.converged) and np.max(np.abs(r.T / integral(r) - 1)) < 1e-6
    q, r = np.arange(len(X)), S.Result(s, *s.heads.ends(X))
    rays, a = S._Rays(r, False, True), s.solve(X)
    rays.start, rays.panels, rays.DT, rays.U = a.first[:-1].copy(), np.diff(a.first), [a.DT], [a.U]
    for _ in range(40):
        rays.again(q, rays.start, rays.panels, 1e-14)
    assert np.max(np.abs(np.linalg.norm(rays.arrays()[1], axis=1) - 1)) < 1e-14 and np.max(np.abs(r.T / a.T - 1)) < 1e-8
    try:
        S.PANELS, most = 32, S.PANELS
        assert not np.any(s.solve(X).converged[X[:, 0] > 10])                   # too few panels: said, not hidden
    finally:
        S.PANELS = most


@cases(DIMS)
def test_thin_layers(d):
    """ layers one sample thin, which lie between the nodes of a ray's first panels, count in T """
    n = (61, 401) if d == 2 else (31, 31, 201)
    for w in (1.5, 5.0):
        V = np.full(n, 3.0)
        V[..., [n[-1] * k // 10 for k in (1, 3, 5, 8)]] = w
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                                                   # (smoothed)
            s = fnes.FNES(fnes.Grid(V, [0.0] * d, [1.5] * (d - 1) + [10.0]), [0.7] * d, heads=1).fit(n_train=300, progress=False, device='cpu')
        r = s.solve(s.medium.sample(300, s.xs, 1))
        e = np.abs(r.T / -(r.frechet() @ V.ravel()) - 1)
        print(f'    {np.max(e):.1e}, {np.sum(~r.converged)} not converged')
        assert np.max(e) < 1e-7


@cases(DIMS)
def test_sharp_formula(d):
    """ v = 3 + tanh((z - 1) / w), a jump of w = 1/13000 of the box: straight down, T has a closed form """
    w, z = 3e-4, 'xyz'[d - 1]
    m = fnes.Formula(f'2 + 2 * step({z} - 1, {w})', (0,) * d, (4,) * (d - 1) + (2,))
    s = fnes.FNES(m, [0.5] * (d - 1) + [0.3])
    assert s.heads.K == 8                                                                     # not a smooth model
    s = fnes.FNES(m, s.xs, heads=1).fit(n_train=300, iters=5, progress=False, device='cpu')
    X = np.column_stack([np.full((60, d - 1), 0.5), np.linspace(0.5, 2, 60)])
    F = lambda y: w * (3 * y - np.logaddexp(y + np.log(2), -y)) / 8
    e = np.abs(s.solve(X).T / (F((X[:, -1] - 1) / w) - F((0.3 - 1) / w)) - 1)
    print(f'    {np.max(e):.1e}')
    assert np.max(e) < 1e-8


@cases(DIMS)
def test_inside_arrays(d):
    """ a point on a ray, with room for 3 numbers, is found from d coordinates only: a read beyond the arrays' ends can crash the GPU """
    from numba import njit
    from fnes.core import sweep
    x = np.zeros(3)
    njit(boundscheck=True)(sweep._place.py_func)(0.3, 0.5, np.zeros(d), np.ones((d, 8)), np.zeros(d), np.empty(9), np.empty(8), x)
    np.testing.assert_allclose(x[:d], 0.325)


@cases(DIMS)
def test_rays_and_amplitude(d):
    """ the rays of a constant velocity gradient are circles; the amplitude from the closed form's derivatives, and near the source """
    s = solver('linear', d)
    X, a, b = queries(s)
    r = s.solve(X)
    P = r.rays(41)
    assert np.max(np.abs(P[:, 0] - a)) < 1e-14 and np.max(np.abs(P[:, -1] - b)) < 1e-13
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    assert np.max(np.abs(seg / seg.mean(1, keepdims=True) - 1)) < 1e-2                    # equally far apart
    t = np.array([t_linear(P[:, 0], P[:, i]) + t_linear(P[:, i], P[:, -1]) for i in range(1, 40)])
    assert np.max(np.abs(t - r.T)) < 1e-12                                                    # every point lies on the fastest path
    assert np.allclose(r.rays([0.25, 0.5]), P[:, [10, 20]], atol=1e-13)
    M = r.d2T[:, :d, d:]
    u = [np.linalg.svd(g[:, None])[2][:, 1:] for g in (r.source_gradient, r.gradient)]      # the planes across the ray
    D = np.abs(np.linalg.det(u[0] @ M @ u[1].transpose(0, 2, 1)))
    L = np.linalg.norm(r.source_gradient, axis=1) / (D if d == 2 else np.sqrt(D))
    assert np.allclose(r.spreading, L, rtol=1e-9)
    near = s.solve(s.xs + 1e-3 * np.eye(d))
    assert np.allclose(near.spreading, 1e-3, rtol=1e-2) and np.allclose(near.amplitude, 1e-3 ** (-(d - 1) / 2), rtol=1e-2)


@cases(('cubic', 'grid', 'body'), DIMS)
def test_frechet(model, d):
    """ sensitivities: T is homogeneous of degree -1 in the velocity, and against differences for a change of the model """
    s = solver(model, d, False, 4 if model != 'grid' else 2)
    X = queries(s, 30)[0]
    r, m = s.solve(X), s.medium
    J, rng = r.frechet(), np.random.default_rng(0)
    if model == 'body':
        assert m.param_names == ['a', 's'] and J.shape == (30, 2)
        dp, p0 = np.array([1e-5, -2e-5]), dict(a=0.8, s=0.15)
        new = lambda c: fnes.Formula(m.text, m.xmin, m.xmax, {k: p0[k] + c * e for k, e in zip(m.param_names, dp)})
        want = J @ dp
    else:
        assert np.allclose(J @ m.V.ravel(), -r.T, rtol=1e-8)
        x, y = np.indices(m.V.shape) / (m.n[0] - 1), rng.normal(size=30)
        dV = 1e-5 * np.prod([np.sin(rng.uniform(2, 6) * u + k) for k, u in enumerate(x)], 0)
        assert np.isclose(y @ (J @ dV.ravel()), (J.T @ y) @ dV.ravel(), rtol=1e-9)
        new = lambda c: fnes.Grid(m.V + c * dV, m.xmin, m.xmax, order=m.order, smooth=False)
        want = J @ dV.ravel()
    T = []
    for c in (1, -1):
        q = fnes.FNES(new(c), s.xs, heads=s.heads.K)
        q.heads.theta[:] = s.heads.theta
        T.append(q.solve(X).T)
    e = np.abs((T[0] - T[1]) / 2 - want) / np.max(np.abs(want))
    assert np.quantile(e, 0.9) < 1e-6


@cases(DIMS)
def test_walls(d):
    """ v = 1 + 2 z on 3 x 1 (x 1): the free ray is an arc that rises to z = 1.41; with walls it is an arc to the wall z = 1, a part along it
        and an arc back """
    lo, hi, z = [0] * d, [3] + [1] * (d - 1), np.linspace(0, 1, 41)
    a, b = np.full(d, 0.5), np.full((1, d), 0.5)
    a[0], b[0, 0], a[-1], b[0, -1] = 0.1, 2.9, 0.8, 0.8
    solve = lambda m: fnes.FNES(m, a, heads=2).fit(n_train=1000, progress=False, device='cpu').solve(b)
    t = lambda p, q: np.arccosh(1 + 4 * np.sum((p - q) ** 2) / (2 * (1 + 2 * p[-1]) * (1 + 2 * q[-1]))) / 2
    r, x = solve(fnes.Grid(np.broadcast_to(1 + 2 * z, (121,) + (41,) * (d - 1)), lo, hi)), np.sqrt(1.5 ** 2 - 1.3 ** 2)
    T = 2 * t(np.array([0, 0.8]), np.array([x, 1])) + (2.8 - 2 * x) / 3
    assert np.max(r.rays(201)[..., -1]) < 1 + 2 / 40 and abs(r.T[0] / T - 1) < 1e-2
    f = solve(fnes.Formula(f"1 + 2 * {'xyz'[d - 1]}", lo, hi))
    assert abs(f.T[0] / t(a, b[0]) - 1) < 1e-13 and abs(np.max(f.rays(201)[..., -1]) - np.hypot(1.4, 1.3) + 0.5) < 1e-3


@cases(('cubic', 'body'), (False, True))
def test_save_and_load(model, pairs):
    s = solver(model, 2, pairs, 4)
    X = queries(s, 50)[0]
    with tempfile.TemporaryDirectory() as d:
        s.save(os.path.join(d, 'solver.npz'))
        q = fnes.FNES.load(os.path.join(d, 'solver'))
    assert repr(q) == repr(s) and np.array_equal(q.solve(X).T, s.solve(X).T)


def test_velocity():
    """ the spline and the formula with their derivatives; uneven and scattered samples """
    f = '2 + step(x - 0.4, 0.2) * sin(3 * y) + x^3 * y / 5 - sqrt(1 + x) * atan2(y, 2) + pi^2 / 10'
    g = lambda x, y: 2 + (1 + np.tanh((x - 0.4) / 0.2)) / 2 * np.sin(3 * y) + x ** 3 * y / 5 - np.sqrt(1 + x) * np.arctan2(y, 2) + np.pi ** 2 / 10
    m, X = fnes.Formula(f, (0, 0), (1, 1)), np.random.default_rng(0).uniform(0.05, 0.95, (100, 2))
    u = np.linspace(0, 1, 121)
    G = fnes.Grid(g(*np.meshgrid(u, u, indexing='ij')), (0, 0), (1, 1), extend='mirror')
    for k, tol in ((m, (1e-14, 1e-8, 1e-7)), (G, (1e-4, 1e-2, 10))):
        v, dv, ddv = k.vgh(X)
        assert np.max(np.abs(v - g(*X.T))) < tol[0] and np.max(np.abs(v - k.v(X))) < 1e-14
        assert np.max(np.abs(dv - differences(m.v, X, 1e-3))) < tol[1]
        assert np.max(np.abs(ddv - differences(lambda Y: m.vgh(Y)[1], X, 1e-3))) < tol[2]
    ax = [np.linspace(0, 1, 60) ** 1.3, np.linspace(0, 1, 50)]
    A = fnes.Grid.from_axes(ax, g(*np.meshgrid(*ax, indexing='ij')))
    P = np.random.default_rng(1).uniform(0, 1, (5000, 2))
    B = fnes.Grid.from_points(P, g(*P.T), xmin=(0, 0), xmax=(1, 1))
    assert np.max(np.abs(A.v(X) - g(*X.T))) < 1e-3 and np.max(np.abs(B.v(X) - g(*X.T))) < 1e-2
    A = fnes.Grid.from_axes(ax, 2 + 0.6 * np.add.outer(*ax), order=3, bounds='reflect')
    assert A.order == 3 and np.max(np.abs(A.V - 2 - 0.6 * np.add.outer(*[np.linspace(0, 1, k) for k in A.n]))) < 1e-13
    assert np.array_equal(fnes.Formula('2 + z * x', (0, 0), (1, 1)).v(X), fnes.Formula('2 + y * x', (0, 0), (1, 1)).v(X))


@cases(DIMS, (False, True))
def test_gpu(d, pairs):
    """ the GPU's training kernels give the CPU's values in single precision, its fit() as low a mean traveltime, and its solve() the CPU's
        results in double precision, also for rays that it leaves to the CPU (skipped without a GPU) """
    from fnes.compilation import gpu
    if not gpu():
        return print('    no GPU: skipped')
    from fnes.core.gpu import Rays, Solver
    from fnes.core.heads import PANELS
    s = solver('cubic', d, pairs)
    H, X = s.heads, queries(s, 500)[0]
    A, E = H.headings(H.features(X)), Rays(H, X, PANELS)
    near = lambda x, y, e: np.max(np.abs(x.get() - y)) < e * np.max(np.abs(y))
    assert near(E.times(E.xp.asarray(A)), H.times(X, A), 1e-5)
    G, C = E.terms(E.xp.asarray(A[:, 0]))
    _, G0, C0, _ = H.terms(X, A[:, 0].copy())
    assert near(G, G0, 1e-3) and near(C, C0, 1e-3)
    g = fnes.FNES(s.medium, s.xs, heads=2).fit(n_train=1000, progress=False, device='gpu')
    assert abs(g.history[-1] / s.history[-1] - 1) < 1e-4
    X[0] = X[0, -d:].tolist() * 2 if pairs else s.xs                                          # x_r = x_s
    X[1, 0] = 5                                                                              # outside
    for kw in (dict(neighbours=0), dict(neighbours=8), *[dict(thorough=True)] * pairs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            warnings.simplefilter('error', RuntimeWarning)                                    # (numpy's)
            a, b = (s.solve(X, device=x, **kw) for x in ('cpu', 'gpu'))
            steps, Solver.STEPS, Solver.FEW = Solver.STEPS, 1, 10
            c, Solver.STEPS, Solver.FEW = s.solve(X, device='gpu', **kw), steps, 256
        for r in (b, c):
            assert r.T[0] == 0 and np.isnan(r.T[1]) and np.all(r.converged[2:]) and np.array_equal(np.diff(r.first) == 0, np.diff(a.first) == 0)
            assert np.max(np.abs(r.T / a.T - 1)[2:]) < 1e-8 and np.max(np.abs(r.dT - a.dT)[2:]) < 1e-6 * np.max(np.abs(a.dT[2:]))
            assert np.nanquantile(np.abs(r.d2T - a.d2T) / np.nanmax(np.abs(a.d2T), (1, 2), keepdims=True), 0.99) < 1e-4
            assert np.max(np.abs(r.rays(5)[2:] - a.rays(5)[2:])) < 1e-4
        if pairs:
            assert np.array_equal(b.T[2:], s.solve(np.roll(X, d, 1), device='gpu', **kw).T[2:])   # (a pair outside, too: a warning)
    j, most, Solver.STEPS = np.roll(np.arange(2, len(X)), 7), Solver.STEPS, 1                  # from rays far off, much later at first than the time to beat
    free = E.xp.cuda.Device().mem_info[0]
    E.xp.empty(int(0.9 * free), np.uint8)                                                     # earlier calls' memory, which cupy keeps, is used again
    assert Solver(H, PANELS).buffer.size >= min(0.4 * free, Solver.MEMORY)
    b = Solver(H, PANELS).again(*H.ends(X[2:]), np.zeros(len(j), bool), a.first[j], np.diff(a.first)[j], a.DT, a.U, 40, 1e-14, a.T[2:] * (1 + 1e-5), True)
    Solver.STEPS = most
    assert np.all(b[3] < 1e-7) and np.max(np.abs(b[0] / a.T[2:] - 1)) < 1e-8
    m, x0 = s.medium, 1e5 * (np.ones(d) if pairs else np.arange(1, d + 1))                            # large coordinates
    far = fnes.FNES(fnes.Grid(m.V, m.xmin + x0, m.xmax + x0, order=3), None if pairs else s.xs + x0, heads=2)
    far.heads.theta[:] = H.theta
    Y = X[2:] + (np.tile(x0, 2) if pairs else x0)
    a, b, E = s.solve(X[2:]), far.solve(Y, device='gpu'), Rays(far.heads, Y, PANELS)
    assert np.all(b.converged) and np.max(np.abs(b.T / a.T - 1)) < 1e-8 and near(E.times(E.xp.asarray(A[2:])), H.times(X[2:], A[2:]), 1e-5)


def test_no_late_compilation():
    """ after compile_kernels nothing compiles, whatever the medium, the queries and their arrays """
    from fnes.compilation import _events
    fnes.compile_kernels(DIMS)
    fnes.compile_kernels(2, numbers=6)

    class Count:
        names = []
        show = lambda self, name: self.names.append(name)
        step = lambda self: None
    with _events(Count()):
        for d in DIMS:
            for m in ('body', 'cubic', 'grid'):
                for pairs in (False, True):
                    s = fnes.FNES(solver(m, d).medium, None if pairs else [0.2] * d, heads=2).fit(n_train=100, iters=2, progress=False, device='cpu')
                    X = queries(s, 6)[0]
                    X.setflags(write=False)
                    for Y in (X, X.astype(np.float32), np.asfortranarray(X), X[::2], np.broadcast_to(X[:1], X.shape), X.tolist()):
                        s.solve(Y, thorough=pairs)
                        r = s.solve(Y)
                    r.rays(5), r.rays([0, 0.5]), r.amplitude, r.frechet(), s.medium.v(r.xr[::2]), s.medium.v(np.broadcast_to(0.5, (3, d)))
        fnes.FNES(solver('cubic', 2).medium, numbers=6, heads=1).fit(n_train=100, iters=2, progress=False, device='cpu').solve([[0.1, 0.1, 0.9, 0.9]])
    assert not Count.names, Count.names


def test_messages():
    """ what a user can get wrong is said """
    ok, box = np.full((8, 8), 2.0), ((0, 0), (1, 1))
    raises('positive', lambda: fnes.Grid(ok - 2, *box))
    raises('box', lambda: fnes.Grid(ok, (0, 0), (1, 0)))
    raises('shape', lambda: fnes.Grid(ok[0], (0,), (1,)))
    raises('allowed', lambda: fnes.Formula('2 + w', *box))
    raises('allowed', lambda: fnes.Formula('__import__("os")', *box))
    raises('positive', lambda: fnes.Formula('x - 0.5', *box))
    raises('box', lambda: fnes.Grid(ok, 0, 1))
    for layer in (abs(np.arange(64) - 32) < 3, np.arange(64) // 2 == 16):                     # (the first falls to -0.0135 between two looks)
        raises('smooth=True', lambda: fnes.Grid(np.where(layer[:, None], 0.2, 2.0) * np.ones((64, 64)), *box, smooth=False))
    raises('edges', lambda: fnes.Grid(ok, *box, bounds={'top': 'reflect'}))
    raises('bounds', lambda: fnes.Grid(ok, *box, bounds='none'))
    raises('numbers', lambda: fnes.compile_kernels(numbers=(5, 12)))
    raises('one sample per node', lambda: fnes.Grid.from_axes([np.arange(8), np.arange(9)], ok))
    raises('outside', lambda: fnes.FNES(fnes.Grid(ok, *box), (2, 2)))
    raises('outside', lambda: fnes.FNES(fnes.Grid(ok, *box), (0.5, np.nan)))
    raises('coordinates of one source', lambda: fnes.FNES(fnes.Grid(ok, *box), (0.5, 0.5, 0.5)))
    raises('at least 1', lambda: fnes.FNES(fnes.Grid(ok, *box), heads=0))
    raises('fit()', lambda: fnes.FNES(fnes.Grid(ok, *box), (0.5, 0.5)).solve([[0.1, 0.1]]))
    raises('dim', lambda: fnes.compile_kernels(4))
    raises('device', lambda: fnes.compile_kernels(device='tpu'))
    s = solver('body', 2)
    raises('CPU', lambda: s.fit(device='gpu'))
    raises('receivers', lambda: s.solve(np.zeros((3, 3))))
    for k in ('neighbours', 'steps', 'window', 'tol'):
        raises(k, lambda: s.solve([[0.5, 0.5]], **{k: -1}))
    raises('pairs of points', lambda: s.solve([[0.5, 0.5]], thorough=True))
    raises('kept no rays', lambda: s.solve(np.full((1, 2), 0.5), paths=False).rays())
    for q, k in ((s, 0), (solver('body', 2, True), 2)):
        X = np.array([[0.4, 0.5, 0.6, 0.7], [0.4, 0.5, 2.0, 2.0], [0.4, 0.5, np.nan, 0.5]])[:, 2 - k:]
        r = warns('2 of 3 queries', lambda: q.solve(X))
        assert r.converged.tolist() == [True, False, False] and abs(r.T[0] / q.solve(X[:1]).T[0] - 1) < 1e-12
        for v in (r.T, r.dT, r.d2T, r.rays(3), r.amplitude):
            assert np.all(np.isfinite(v[0])) and np.all(np.isnan(v[1:]))
    assert len(s.solve([[0.5, 0.5]])) == 1 and len(s.solve(np.empty((0, 2)))) == 0
    warns('jumps too sharply', lambda: fnes.Grid(np.where(np.arange(64)[:, None] < 32, 1.0, 4.0) * np.ones((64, 64)), *box))
    warns('time limit', lambda: fnes.FNES(s.medium, s.xs, heads=2).fit(max_runtime=0, device='cpu'))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        r = s.solve(np.vstack([s.xs, [[0.5, 0.5]]]))                                        # the source itself
        n = s.solve(np.vstack([s.xs, [[0.5, 0.5]], [[0.5, 0.52]]]))
        assert n.T[0] == 0 and np.all(np.isnan(n.dT[0])) and np.all(np.isfinite(n.dT[1:])) and abs(n.T[1] / r.T[1] - 1) < 1e-12
        assert r.T[0] == 0 and np.all(np.isnan(r.amplitude) == [True, False]) and np.array_equal(r.rays(3)[0], np.repeat(s.xs[None], 3, 0)) and len(s.solve(np.empty((0, 2)))) == 0


if __name__ == '__main__':
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith('test_') and (len(sys.argv) == 1 or any(a in name for a in sys.argv[1:])):
            t0 = time.time()
            try:
                test()
            except Exception:
                import traceback
                traceback.print_exc()
                failed += 1
            print(f'{name}: {time.time() - t0:.1f} s', flush=True)
    print(f'{failed} failed' if failed else 'all passed')
    sys.exit(failed)
