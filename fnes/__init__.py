"""
FNES, the Fermat-Newton eikonal solver: first-arrival traveltimes, rays, amplitudes and their derivatives in 2-D and 3-D velocity models.
    import fnes
    medium = fnes.Grid(V, xmin, xmax)               # velocities on a grid, or fnes.Formula('2 + 0.5 * y', xmin, xmax)
    solver = fnes.FNES(medium, xs).fit()
    r = solver.solve(X)                             # r.T, r.gradient, r.rays(), r.amplitude, ..
"""
from .compilation import compile_kernels, first_use
from .formula import Formula
from .media import Grid
from .solver import FNES, Result

__version__ = '0.1.0'
__all__ = ['FNES', 'Result', 'Grid', 'Formula', 'compile_kernels']
first_use(2)
