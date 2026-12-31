"""
Formula: a velocity model given by a formula in the coordinates. sympy differentiates it twice, numba compiles the code written from that.
"""
import ast
import hashlib
import importlib.util
import os
import sys
import numpy as np
from .compilation import cache_base
from .media import Medium, resolve

FUNCTIONS = ('exp', 'log', 'sqrt', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'atan', 'atan2')
ADDRESS, PARAMS = 14, 16                                            # places in a formula's table: the compiled code, the parameters
SOURCE = '''# written by fnes.formula: v and its first and second derivatives (mode 0), or v (else)
import math
from numba import cfunc, types


def f(SP, {xs}, out, mode):
{body}

F, P = types.float64, types.CPointer(types.float64)
entry = cfunc(types.void(P, {fs}, P, types.int64), cache=True, error_model='numpy',
              fastmath={{'nsz', 'arcp', 'contract', 'afn', 'reassoc'}})(f)
'''


class Formula(Medium):
    """ A velocity model on the box [xmin, xmax] given by a formula, a string:
            Formula('2 + 0.5 * z', (0, 0, 0), (1, 1, 1))
            Formula('v0 - a * exp(-((x - 1)^2 + y^2) / (2 * s^2))', (-1, -1), (2, 1), params=dict(v0=2.0, a=1.0, s=0.3))
        of numbers, x, y, z (in 2-D y and z both are the second coordinate), pi, parameters, + - * / ** (or ^), and the functions exp log
        sqrt sin cos tan sinh cosh tanh atan atan2(y, x) and step(u, w) = (1 + tanh(u / w)) / 2, a smooth step from 0 to 1 at u = 0.
        bounds: 'none' (rays may leave the box, where the formula goes on, by up to ten of its diagonals) or 'wall', for every edge or per
        edge as {'x-': .., 'z+': ..} """
    def __init__(self, expr, xmin, xmax, params=None, bounds='none'):
        import sympy as sp
        self.xmin, self.xmax = [[float(x) for x in np.ravel(b)] for b in (xmin, xmax)]
        self.dim = len(self.xmin)
        if self.dim not in (2, 3) or len(self.xmax) != self.dim or not all(a < b for a, b in zip(self.xmin, self.xmax)):
            raise ValueError(f'xmin, xmax: the box, 2 or 3 increasing pairs, not {xmin}, {xmax}')
        self.bounds, self.text = resolve(bounds, self.dim, 'none'), expr
        if any(b not in ('none', 'wall') for p in self.bounds for b in p):
            raise ValueError(f"bounds of a formula: 'none' or 'wall', not {bounds!r}")
        self.param_names = sorted(params or {})
        self.p = np.array([float(params[k]) for k in self.param_names])
        self._x, self._p = [sp.Symbol(c, real=True) for c in 'xyz'[:self.dim]], [sp.Symbol(f'p{i}', real=True) for i in range(len(self.p))]
        self.expr = _read(expr, dict(zip('xyz', self._x)) | dict(z=self._x[-1]) | dict(zip(self.param_names, self._p)))
        self.f, address = _compiled(self.expr, self._x, self._p)
        self._table = np.zeros(PARAMS + len(self.p))
        self._table[ADDRESS], self._table[PARAMS:] = address, self.p
        v = self.v(np.stack(np.meshgrid(*[np.linspace(a, b, 33) for a, b in zip(self.xmin, self.xmax)], indexing='ij'), -1).reshape(-1, self.dim))
        if not np.all(np.isfinite(v) & (v > 1e-12 * np.max(v))):               # (the kernels take 1e-30 for a velocity <= 0)
            raise ValueError(f'the velocity {expr} is not finite and positive everywhere in the box')

    def table(self):
        """ the kernels' table (core.medium.tables) """
        return self._table

    def dv_dp(self, X):
        """ the derivatives of the velocity with respect to the parameters (n, number of parameters) at the points X (n, d) """
        import sympy as sp
        out = sp.lambdify(self._x + self._p, [sp.diff(self.expr, p) for p in self._p], 'numpy')(*np.asarray(X, float).T, *self.p)
        return np.stack([np.broadcast_to(o, len(X)) for o in out], 1) if out else np.empty((len(X), 0))

    def __repr__(self):
        return f"Formula({self.text!r}{''.join(f', {k}={v:g}' for k, v in zip(self.param_names, self.p))})"


def _read(text, names):
    """ the sympy expression of a formula (nothing of the text is executed) """
    import operator
    import sympy as sp
    calls = {k: getattr(sp, k) for k in FUNCTIONS} | {'step': lambda u, w: (1 + sp.tanh(u / w)) / 2}
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
           ast.USub: operator.neg, ast.UAdd: operator.pos}

    def walk(e):
        if isinstance(e, ast.Constant) and type(e.value) in (int, float):
            return sp.Integer(e.value) if isinstance(e.value, int) else sp.Float(e.value, 17)
        if isinstance(e, ast.Name) and (e.id in names or e.id == 'pi'):
            return names.get(e.id, sp.pi)
        if isinstance(e, ast.BinOp) and type(e.op) in ops:
            return ops[type(e.op)](walk(e.left), walk(e.right))
        if isinstance(e, ast.UnaryOp) and type(e.op) in ops:
            return ops[type(e.op)](walk(e.operand))
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in calls and not e.keywords:
            return calls[e.func.id](*map(walk, e.args))
        raise ValueError(f'the formula {text!r}: {ast.unparse(e)!r} is not allowed. It takes numbers, {", ".join([*names, "pi"])}, + - * / **, '
                         f'and the functions {", ".join(calls)}')
    try:
        tree = ast.parse(text.replace('^', '**').strip(), mode='eval').body
    except SyntaxError as e:
        raise ValueError(f'the formula {text!r}: {e.msg}') from None
    return walk(tree)


def _compiled(v, xs, ps):
    """ (f, address): the function written for the expression v of xs and the parameters ps, and its compiled code's address """
    import sympy as sp
    from sympy.printing.pycode import PythonCodePrinter

    class Printer(PythonCodePrinter):
        def _print_Float(self, e):
            return repr(float(e))
    out, pr = [v, *(sp.diff(v, x) for x in xs), *(sp.diff(v, a, b) for i, a in enumerate(xs) for b in xs[i:])], Printer()

    def code(exprs):
        temps, res = sp.cse(exprs, symbols=sp.numbered_symbols('t'), order='none')
        return [f'{a} = {pr.doprint(b)}' for a, b in temps] + [f'out[{i}] = {pr.doprint(e)}' for i, e in enumerate(res)]
    body = [f'    {p} = SP[{PARAMS + i}]' for i, p in enumerate(ps)] + ['    if mode == 0:'] + [' ' * 8 + s for s in code(out)] + ['    else:']
    src = SOURCE.format(xs=', '.join(map(str, xs)), fs=', '.join('F' for _ in xs), body='\n'.join(body + [' ' * 8 + s for s in code([v])]) + '\n')
    name = 'formula_' + hashlib.sha256(src.encode()).hexdigest()[:16]
    if name not in sys.modules:
        path = os.path.join(cache_base(), 'formulas', name + '.py')
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(f'{path}.{os.getpid()}', 'w') as file:
                file.write(src)
            os.replace(file.name, path)
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)   # numba's cache looks for it there
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name].f, sys.modules[name].entry.address
