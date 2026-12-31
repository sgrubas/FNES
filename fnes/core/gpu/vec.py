"""
core/vec.py for the GPU: medium.py, ray.py and sweep.py of fnes.core, loaded in the packages gpu.single and gpu.double, take their decorator,
their numbers and their operations on 8 numbers from here, and so compile to functions of the device in single or in double precision.
"""
from math import atan2 as arctan2, ceil, cos, floor, sin, sqrt      # noqa: F401
import numpy as np
from llvmlite import ir
from numba import cuda, prange                                      # noqa: F401
from numba.cuda import types
from numba.cuda.extending import intrinsic
if not hasattr(np, 'row_stack'):                                    # numba-cuda 0.30 with a numpy that no longer has it
    np.row_stack = np.vstack
from numba.cuda.np.arrayobj import populate_array

SINGLE = __name__.split('.')[-2] == 'single'
real, TINY, ROUND = (np.float32, np.float32(3e-7), np.float32(1e-6)) if SINGLE else (float, 1e-10, 1e-14)
TRIES, FLOOR, LEFT = 1, 1e-8 if SINGLE else 0.0, 1e-6               # a ray that is not at its minimum in time leaves the kernel, so that the others need not wait
FM = {'nsz', 'arcp', 'contract', 'afn', 'reassoc'}                  # (medium.py's)


def _single(x):
    return np.float32(x) if type(x) is float else tuple(map(_single, x)) if type(x) is tuple else x


def constants(f):
    """ the function f with its numbers in this package's precision """
    if SINGLE:
        c = f.__code__
        f.__code__ = c.replace(co_consts=_single(c.co_consts))
    return f


def njit(parallel=False, **_):
    """ a function of the device; those that loop over the queries are the CPU's """
    def wrap(f):
        if parallel:
            return f
        return cuda.jit(device=True, fastmath=FM)(constants(f))
    return wrap


@njit()
def set(y, g, x):
    for i in range(8):
        y[i] = g * x[i]


@njit()
def add(y, g, x):
    for i in range(8):
        y[i] += g * x[i]


@njit()
def fma(y, a, b):
    for i in range(8):
        y[i] += a[i] * b[i]


@njit()
def dot(a, b):
    s = 0.0
    for i in range(8):
        s += a[i] * b[i]
    return s


# numbers at the nodes of a panel (see core/vec.py): the threads 8 k .. 8 k + 7 of a warp work on one ray, each at its own node
NODES, QN = 1, (0,)


@njit()
def node(i):
    return cuda.threadIdx.x & 7


@njit()
def place(j):
    return 0


@njit()
def at(x, j):
    y = x[0]
    for i in range(1, 8):
        y = x[i] if i == j else y
    return y


@njit()
def addat(x, j, a):
    for i in range(8):
        x[i] += a if i == j else 0.0


@njit()
def nset(y, g, x):
    y[0] = g * x[0]


@njit()
def nadd(y, g, x):
    y[0] += g * x[0]


@njit()
def nfma(y, a, b):
    y[0] += a[0] * b[0]


@njit()
def npart(a, b):
    return a[0] * b[0]


@njit()
def cast(t, j):
    k = cuda.threadIdx.x & 24
    return cuda.shfl_sync(255 << k, t, k + j)


@njit()
def total(t):
    m = 255 << (cuda.threadIdx.x & 24)
    t += cuda.shfl_xor_sync(m, t, 1)
    t += cuda.shfl_xor_sync(m, t, 2)
    t += cuda.shfl_xor_sync(m, t, 4)
    return cast(t, 0)                                               # (to the last bit the same for all)


@njit()
def copy8(y, x):
    for i in range(8):
        y[i] = cast(x[0], i)


@njit()
def gather(x, y):
    copy8(y, x)
    return y


@njit()
def share(x, j, y):
    for i in range(8):
        y[i] = cast(x[0, i], j)


@njit()
def napply(y, a, x, R, C):
    y[0] += a * dot(C[cuda.threadIdx.x & 7], x)


@njit()
def formula(D, SP, x, r, mode):
    """ (media given by formulas stay on the CPU) """


def _local(number, *shape):
    """ an uninitialized array on the stack """
    F, bytes_ = {'float32': (ir.FloatType(), 4), 'float64': (ir.DoubleType(), 8), 'int64': (ir.IntType(64), 8)}[number.name]
    n, t = [len(s) for s in shape], types.Array(number, len(shape), 'C')

    def code(context, builder, sig, args):
        ip, size, strides = context.get_value_type(types.intp), bytes_, []
        for k in reversed(n):
            strides.insert(0, ir.Constant(ip, size))
            size *= k
        with builder.goto_entry_block():
            p = builder.bitcast(builder.alloca(ir.ArrayType(F, max(size // bytes_, 1))), F.as_pointer())
        a = context.make_array(t)(context, builder)
        populate_array(a, data=p, shape=[ir.Constant(ip, k) for k in n], strides=strides, itemsize=ir.Constant(ip, bytes_), meminfo=None)
        return a._getvalue()
    return t(*shape), code


REAL = types.float32 if SINGLE else types.float64


@intrinsic
def local1(typingctx, i):
    return _local(REAL, i)


@intrinsic
def local2(typingctx, i, j):
    return _local(REAL, i, j)


@intrinsic
def local3(typingctx, i, j, k):
    return _local(REAL, i, j, k)


@intrinsic
def ints2(typingctx, i, j):
    return _local(types.int64, i, j)
