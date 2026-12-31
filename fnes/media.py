"""
Velocity models. Medium: what the solver takes; Grid: velocities sampled on a grid, as a smooth spline; Formula: fnes.formula.
"""
import functools
import inspect
import json
from math import comb, factorial
import numpy as np

KINDS = ('wall', 'reflect', 'constant', 'none')
PAD = 48                                                            # samples continued beyond a 'constant' edge


def resolve(bounds, dim, default):
    """ bounds -> [(lower, upper)] * dim: a string for every edge, a dict {'x-': 'wall', 'z+': ...}, or pairs """
    out = [[default, default] for _ in range(dim)]
    if isinstance(bounds, str):
        out = [[bounds, bounds] for _ in range(dim)]
    elif isinstance(bounds, dict):
        for key, kind in bounds.items():
            if key not in ('x-', 'x+', 'y-', 'y+', 'z-', 'z+'):
                raise ValueError(f"bounds: the edges are 'x-', 'x+', 'y-', 'y+', 'z-', 'z+' (in 2-D y and z are the same), not {key!r}")
            out[{'x': 0, 'y': 1, 'z': dim - 1}[key[0]]][key[1] == '+'] = kind
    elif bounds is not None:
        out = [list(p) for p in bounds]
    if len(out) != dim or any(len(p) != 2 or k not in KINDS for p in out for k in p):
        raise ValueError(f'bounds: {KINDS} for every edge, not {bounds!r}')
    return [tuple(p) for p in out]


class Medium:
    """ A velocity model on the box [xmin, xmax], 2-D or 3-D. Subclasses set dim, xmin, xmax, bounds. The arguments of the constructor are
        kept (spec): state(medium) and from_state save and rebuild it """
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        init, sig = cls.__init__, inspect.signature(cls.__init__)

        @functools.wraps(init)
        def recorded(self, *args, **kwargs):
            b = sig.bind(self, *args, **kwargs)
            b.apply_defaults()
            self.spec = (type(self).__name__, {k: v for k, v in b.arguments.items() if k != 'self'})
            init(self, *args, **kwargs)
        cls.__init__ = recorded

    def _at(self, X, m):
        from .core.medium import own, tables, velocity
        X = own(np.atleast_2d(np.asarray(X, float)))
        if X.shape[1] != self.dim:
            raise ValueError(f'points (n, {self.dim}), not {X.shape}')
        if not hasattr(self, '_tables'):
            self._tables = tables(self)
        out = np.empty((len(X), m))
        velocity(*self._tables, (0,) * self.dim, X, out)
        return out

    def v(self, X):
        """ the velocity (n,) at the points X (n, d) """
        return self._at(X, 1)[:, 0]

    def vgh(self, X):
        """ the velocity (n,), its gradient (n, d) and second derivatives (n, d, d) at the points X (n, d) """
        d = self.dim
        r, (i, j) = self._at(X, 1 + d + d * (d + 1) // 2), np.triu_indices(d)
        H = np.empty((len(r), d, d))
        H[:, i, j] = H[:, j, i] = r[:, 1 + d:]
        return r[:, 0], r[:, 1:1 + d], H

    def walls(self):
        """ is there a wall at the (lower, upper) edges of every axis """
        return [[p[s] == 'wall' for p in self.bounds] for s in (0, 1)]

    def sample(self, n, xs=None, seed=0):
        """ n random receivers (n, d), or without xs pairs (n, 2 d), uniform in the box; their distance to the source is at least 0.02 of the
            box's longest side """
        rng, lo, hi, d, out = np.random.default_rng(seed), np.asarray(self.xmin), np.asarray(self.xmax), self.dim, np.empty((0, 2 * self.dim))
        while len(out) < n:
            X = lo + (hi - lo) * rng.uniform(size=(2 * n, 2, d))
            if xs is not None:
                X[:, 0] = xs
            X = X[np.linalg.norm(X[:, 1] - X[:, 0], axis=1) > 0.02 * np.max(hi - lo)]
            out = np.concatenate([out, X.reshape(-1, 2 * d)])
        return np.ascontiguousarray(out[:n] if xs is None else out[:n, d:])

    def linear(self):
        """ (v0, g): the velocity's least-squares fit v0 + g . x """
        X = np.random.default_rng(0).uniform(self.xmin, self.xmax, (4096, self.dim))
        c = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), self.v(X), rcond=None)[0]
        return c[0], c[1:]

    def focusing(self):
        """ how strongly the model focuses rays: (the box's diagonal / pi) sqrt(the largest second derivative of v / v), about the number of
            times that a ray along a slow channel could be focused on its way through the box """
        lo, hi = np.asarray(self.xmin), np.asarray(self.xmax)
        n = np.maximum(np.round((hi - lo) / np.max(hi - lo) * (320 if self.dim == 2 else 64)).astype(int), 2) + 1
        v, _, H = self.vgh(np.stack(np.meshgrid(*[np.linspace(a, b, k) for a, b, k in zip(lo, hi, n)], indexing='ij'), -1).reshape(-1, self.dim))
        top, v = [np.max(np.linalg.eigvalsh(H)[:, -1] / v), 0], v.reshape(n)
        for k in range(self.dim):                                   # differences see a jump between the points
            u = np.moveaxis(v, k, 0)
            top.append(np.max((u[2:] - 2 * u[1:-1] + u[:-2]) / u[1:-1]) * ((n[k] - 1) / (hi[k] - lo[k])) ** 2)
        return np.linalg.norm(hi - lo) / np.pi * np.sqrt(max(top))


# ------------------------------------------------------------------------------------------- velocities on a grid
def _cell_matrix(p):
    """ C[e, j]: the coefficient of t^e, t in [0, 1) the place in a cell, in the weight of the sample at offset -(p-1)/2 + j for the B-spline of
        odd degree p """
    offs = list(range(-(p - 1) // 2, (p + 1) // 2 + 1))
    C = np.zeros((p + 1, len(offs)))
    for jj, j in enumerate(offs):
        for k in range(p + 2):
            cc = (p + 1) / 2 - k - j
            if cc >= 0:
                for e in range(p + 1):
                    C[e, jj] += (-1) ** k * comb(p + 1, k) * comb(p, e) * cc ** (p - e)
    return C / factorial(p)


def _coefs1(V, k, order, ends, smooth):
    """ the B-spline coefficients along axis k of the samples V (smooth: the samples themselves), continued beyond the
        axis's edges by ends = (lower, upper):
        'mirror' (the whole-sample mirror: no coefficients stored beyond the edge), 'edge' (the edge sample, PAD
        coefficients) or 'linear' (the odd mirror 2 V_0 - V_j, exact for a linear velocity up to the edge; the
        (order - 1) / 2 coefficients that the box needs). Linear in V (Fréchet derivatives: V = the identity) """
    from scipy.ndimage import spline_filter1d
    g = (order - 1) // 2
    for s, e in enumerate(ends):
        if e != 'mirror':
            w = [(0, 0)] * V.ndim
            w[k] = (PAD, 0) if s == 0 else (0, PAD)
            V = np.pad(V, w, mode='edge') if e == 'edge' else np.pad(V, w, mode='reflect', reflect_type='odd')
    c = V if smooth else spline_filter1d(V, order=order, axis=k, mode='mirror')
    cut = [PAD - g if e == 'linear' else 0 for e in ends]
    return c[(slice(None),) * k + (slice(cut[0], c.shape[k] - cut[1]),)]


def _sharp(V, order, limit=0.02):
    """ the interpolating spline of the samples V half-way between neighbours, along every grid line: (whether V jumps too
        sharply for it, the largest relative overshoot). Overshoot counts where the four samples around are monotone (a
        step: the spline rings beside it; a real peak between samples does not count); a value below half the lowest
        sample is too sharp in any case """
    from scipy.ndimage import spline_filter1d
    w, g = 0.5 ** np.arange(order + 1) @ _cell_matrix(order), (order - 1) // 2
    out, low = 0.0, np.inf
    for k in range(V.ndim):
        U = np.moveaxis(V, k, 0).reshape(V.shape[k], -1)
        for v in np.array_split(U, -(-V.size // 2 ** 24), axis=1):                       # bounded memory
            c = np.pad(spline_filter1d(v, order=order, axis=0, mode='mirror'), ((g, g), (0, 0)), mode='reflect')
            m = sum(w[j] * c[j:j + len(v) - 1] for j in range(order + 1))
            d = np.diff(np.pad(v, ((1, 1), (0, 0)), mode='edge'), axis=0)
            d = np.stack([d[:-2], d[1:-1], d[2:]])
            r = np.maximum(m / np.maximum(v[1:], v[:-1]) - 1, 1 - m / np.minimum(v[1:], v[:-1]))
            out = max(out, float(np.max(r, where=np.all(d >= 0, 0) | np.all(d <= 0, 0), initial=0.0)))
            low = min(low, float(m.min()))
    return out > limit or low < 0.5 * V.min(), max(out, 1 - low / V.min())


class Grid(Medium):
    """ Velocities V sampled on a regular 2-D or 3-D grid over the box [xmin, xmax] (the first and the last samples lie on its edges;
        V[i, j(, k)] at x_i, y_j(, z_k)), as a tensor-product B-spline of odd degree `order`: 5 (four times differentiable) or 3.
            Grid.from_axes(axes, V)          samples on a grid of uneven spacing
            Grid.from_points(P, values)      scattered samples
        bounds, for every edge or per edge as {'x-': .., 'z+': ..}: 'wall' (rays stay inside), 'reflect' (the model continues as its mirror
        image) or 'constant' (as its edge samples).
        smooth: False: the spline passes through the samples; True: the samples are its coefficients, a smoothing over about one sample
        (standard deviation 0.7): a step takes two samples, the velocity never leaves the range of the samples. 'auto': True, with a warning,
        where V jumps so sharply that the interpolating spline would ring; self.smooth has the choice.
        extend: how the spline continues at walls: 'linear' (keeps the velocity's slope at the edge) or 'mirror' (its slope across the edge is 0
        there). An axis whose linear continuation would fall below a quarter of the lowest sample takes the mirror; self.ends has the choice """
    def __init__(self, V, xmin, xmax, order=5, bounds='wall', extend='linear', smooth='auto'):
        V = np.asarray(V, float)
        if order not in (3, 5) or extend not in ('linear', 'mirror'):
            raise ValueError(f"order: 3 or 5, extend: 'linear' or 'mirror', not {order!r}, {extend!r}")
        if V.ndim not in (2, 3) or min(V.shape) < 2:
            raise ValueError(f'V: velocity samples on a 2-D or 3-D grid, not an array of shape {V.shape}')
        if np.shape(xmin) != (V.ndim,) or np.shape(xmax) != (V.ndim,) or not np.all(np.subtract(xmax, xmin) > 0):
            raise ValueError(f'xmin, xmax: the box of V, one increasing pair per axis of V {V.shape}, not {xmin}, {xmax}')
        bad = int(np.sum(~(np.isfinite(V) & (V > 0))))
        if bad:
            raise ValueError(f'V: {bad} of {V.size} velocities are not finite and positive')
        if smooth == 'auto':
            smooth, out = _sharp(V, order)
            if smooth:
                import warnings
                warnings.warn(f'V jumps too sharply from sample to sample for a spline through the samples (it would leave their range by up to '
                              f'{100 * out:.0f} %): FNES takes V smoothed over about one sample, and the results are those of the smoothed '
                              f'model. smooth=True does the same without this message', stacklevel=3)
        self.smooth = self.spec[1]['smooth'] = bool(smooth)            # a saved solver loads with the choice made here
        self.dim, self.order, self.V, self.n = V.ndim, order, V, np.array(V.shape)
        self.xmin, self.xmax = [float(x) for x in xmin], [float(x) for x in xmax]
        self.origin, self.h = self.xmin, np.subtract(self.xmax, self.xmin) / (self.n - 1)
        self.bounds = resolve(bounds, self.dim, 'wall')
        if any('none' in pair for pair in self.bounds):
            raise ValueError("bounds of a grid: 'wall', 'reflect' or 'constant'; it has no velocity beyond its samples")
        kind = {'reflect': 'mirror', 'constant': 'edge', 'wall': extend}
        self.ends = [tuple(kind[b] for b in pair) for pair in self.bounds]
        g, c = (order - 1) // 2, V
        for k in range(self.dim):
            ck = _coefs1(c, k, order, self.ends[k], smooth)
            out = [np.take(ck, i, axis=k).min() for s, i in enumerate((range(g), range(-g, 0))) if self.ends[k][s] == 'linear']
            if out and min(out) < 0.25 * V.min():
                self.ends[k] = tuple('mirror' if e == 'linear' else e for e in self.ends[k])
                ck = _coefs1(c, k, order, self.ends[k], smooth)
            c = ck
        self.pad = [tuple({'mirror': 0, 'edge': PAD, 'linear': g}[e] for e in pair) for pair in self.ends]
        C = _cell_matrix(order)
        self.c, self.C = c, [C, np.arange(1, order + 1)[:, None] * C[1:], (np.arange(2, order + 1) * np.arange(1, order))[:, None] * C[2:]]
        if c.min() <= 0:                                            # a spline with positive coefficients is positive: look around the others
            x = np.stack(np.unravel_index(np.argsort(c, axis=None)[:min(4000, np.sum(c <= 0))], c.shape), -1) - [p[0] for p in self.pad]
            o = np.stack(np.meshgrid(*[np.linspace(-1, 1, 9)] * self.dim, indexing='ij'), -1).reshape(-1, self.dim)
            for r in (1, 1 / 8):                                    # .. within a cell, then closer around the lowest places
                x = np.clip(x[:, None] + r * o, 0, self.n - 1).reshape(-1, self.dim)
                v = self.v(self.xmin + x * self.h)
                x, low = x[np.argsort(v)[:1000]], v.min()
            if low <= 0:
                raise ValueError(f'V jumps so sharply that the spline through the samples falls to {low:.3g}: use smooth=True')

    def index_mode(self, k):
        """ how the samples' index continues beyond axis k's edges: 0 mirrored at both, 1 at the lower, 2 at the upper, 3 at neither """
        lo, hi = [e == 'mirror' for e in self.ends[k]]
        return 0 if lo and hi else 1 if lo else 2 if hi else 3

    def coef_map(self, k):
        """ F_k of axis k: the spline's coefficients are (F_0 x F_1 [x F_2]) V """
        return _coefs1(np.eye(self.n[k]), 0, self.order, self.ends[k], self.smooth)

    def __repr__(self):
        return f"Grid({' x '.join(map(str, self.n))} samples, {self.V.min():.6g} to {self.V.max():.6g})"

    @classmethod
    def from_axes(cls, axes, V, n=None, method='cubic', nmax=None, **kw):
        """ samples V on the tensor product of the increasing coordinates axes[k], of any spacing, as a Grid over the same box: resampled along
            one axis after the other by a spline ('cubic', 'quintic', 'linear') or 'pchip' (monotone, no overshoot at steps) onto n[k] uniform
            samples (default: the axis's span over its smallest spacing, at most nmax = 4097 in 2-D, 401 in 3-D). Samples that jump too sharply
            for a spline are resampled by 'pchip' in place of 'cubic' and 'quintic'. kw: Grid's other arguments """
        from scipy.interpolate import PchipInterpolator, make_interp_spline
        axes, V, degree = [np.asarray(a, float) for a in axes], np.asarray(V, float), dict(linear=1, cubic=3, quintic=5, pchip=None)
        if V.ndim not in (2, 3) or V.shape != tuple(a.size for a in axes) or not all(np.all(np.diff(a) > 0) for a in axes) or method not in degree:
            raise ValueError(f'axes: increasing coordinates, V: one sample per node {tuple(a.size for a in axes)}, not {V.shape}; method: {list(degree)}')
        n = [None if n is None else int(k) for k in np.broadcast_to(n, V.ndim)]
        if method in ('cubic', 'quintic') and _sharp(V, 5)[0]:
            method = 'pchip'
        for k, a in enumerate(axes):
            u = np.linspace(a[0], a[-1], n[k] or min(nmax or (4097 if len(axes) == 2 else 401), int(np.ceil((a[-1] - a[0]) / np.min(np.diff(a)) - 1e-6)) + 1))
            V = PchipInterpolator(a, V, axis=k)(u) if method == 'pchip' else make_interp_spline(a, V, min(degree[method], len(a) - 1), axis=k)(u)
        return cls(V, [a[0] for a in axes], [a[-1] for a in axes], **kw)

    @classmethod
    def from_points(cls, P, values, n=None, method='linear', xmin=None, xmax=None, nmax=None, smoothing=0.0, **kw):
        """ scattered samples (an irregular or unstructured grid: points P (N, d), values (N,)) as a Grid on the box
            [xmin, xmax] (default: the points' bounding box), resampled onto n uniform samples per axis (default: twice the
            points per axis, N^(1/d), at most nmax = 4097 in 2-D, 401 in 3-D): method 'linear' (default; scipy griddata
            on the Delaunay triangulation, the nearest sample outside the points' hull), 'cubic' (2-D: Clough-Tocher,
            C1) or 'rbf' (scipy RBFInterpolator, thin-plate spline, smooth everywhere; smoothing > 0 for noisy data). Where
            the resampled velocity falls below half the lowest sample (an overshoot): the nearest sample. kw: Grid's other arguments """
        from scipy.interpolate import griddata, RBFInterpolator
        P, values = np.asarray(P, float), np.asarray(values, float).ravel()
        N, d = P.shape
        if d not in (2, 3) or len(values) != N or method not in ('linear', 'cubic', 'rbf') or method == 'cubic' and d == 3:
            raise ValueError(f"P (N, 2 or 3), values (N,), not {P.shape}, {values.shape}; method: 'linear', 'cubic' (2-D) or 'rbf', not {method!r}")
        lo = np.min(P, 0) if xmin is None else np.asarray(xmin, float)
        hi = np.max(P, 0) if xmax is None else np.asarray(xmax, float)
        cap = nmax or (4097 if d == 2 else 401)
        if n is None:
            n = min(cap, int(np.ceil(2 * N ** (1.0 / d))) + 1)
        n = [int(n)] * d if np.ndim(n) == 0 else [int(k) for k in n]
        U = np.stack(np.meshgrid(*[np.linspace(lo[k], hi[k], n[k]) for k in range(d)], indexing='ij'), -1).reshape(-1, d)
        if method == 'rbf':
            Vu = RBFInterpolator(P, values, kernel='thin_plate_spline', smoothing=smoothing,
                                 neighbors=None if N <= 4000 else 64)(U)
        else:
            Vu = griddata(P, values, U, method=method)
        out = ~(Vu >= 0.5 * np.min(values))                 # outside the convex hull (nan), or an overshoot
        if out.any():
            Vu[out] = griddata(P, values, U[out], method='nearest')
        return cls(Vu.reshape(n), lo, hi, **kw)


def state(medium):
    """ a flat dict of arrays (for np.savez) that from_state turns back into the same medium: its class and the constructor's arguments """
    name, args = medium.spec
    out = {'medium/class': np.array(name)}
    for k, v in args.items():
        if isinstance(v, np.ndarray):
            out[f'medium/{k}'] = v
        else:
            out[f'medium/{k}#json'] = np.array(json.dumps(v, default=lambda o: o.tolist()))
    return out


def from_state(d):
    """ the medium saved by state in the mapping d """
    from .formula import Formula
    args = {}
    for k in d.keys():
        if k.startswith('medium/') and k != 'medium/class':
            args[k[7:].removesuffix('#json')] = json.loads(str(d[k])) if k.endswith('#json') else d[k]
    return {'Grid': Grid, 'Formula': Formula}[str(d['medium/class'])](**args)
