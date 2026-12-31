"""
The compiled kernels, one source for 2-D and 3-D, one source or pairs:
    vec.py      operations on 8 numbers at once, arrays on the stack
    medium.py   the slowness and its derivatives: tensor B-splines of gridded samples, formulas, walls
    ray.py      the traveltime of a heading and its derivatives (training)
    sweep.py    Newton's method for one ray (solving), the derivatives of T with respect to both end points
    gpu/        medium.py and ray.py for the GPU
and heads.py, the polynomials that give the headings, and their training.
"""
from numba.core import config
from ..compilation import cache

with cache(config):
    from . import ray, sweep                                        # noqa: F401
