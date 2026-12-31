"""
Operations on 8 numbers at once (numba compiles so short a loop one number at a time) and arrays on the stack.
    set(y, g, x): y = g x      add(y, g, x): y += g x      fma(y, a, b): y += a b      dot(a, b): sum a b
on the first 8 entries of contiguous arrays, as two vectors of 4 (numba aligns its arrays to 4 numbers).
    local1(I), local2(I, J), local3(I, J, K)     uninitialized arrays whose shapes are the lengths of tuples (known to the
        compiler); they live as long as the function that makes them. ints2(I, J): of integers
"""
from numpy import arctan2, ceil, cos, floor, sin, sqrt
from llvmlite import ir
from numba import njit, prange, types
from numba.core import cgutils
from numba.extending import intrinsic
from numba.np.arrayobj import populate_array

real, TINY, ROUND = float, 1e-10, 1e-14                             # TINY: an angle, ROUND: a part of T that rounding leaves
TRIES, FLOOR, LEFT = 12, 0.0, 0.0                                   # of sweep.resolve (the GPU's are others)
FLAGS = ('nsz', 'arcp', 'contract', 'afn', 'reassoc')
F, I = ir.DoubleType(), ir.IntType(32)
V = ir.VectorType(F, 4)


def _at(context, builder, sig, args, i):
    """ the two pointers of argument i """
    p = context.make_array(sig.args[i])(context, builder, args[i]).data
    return [builder.bitcast(builder.gep(p, [ir.Constant(I, 4 * k)]), V.as_pointer()) for k in range(2)]


def _load(builder, p):
    return builder.load(p, align=8)


def _spread(builder, g):
    s = builder.insert_element(ir.Constant(V, ir.Undefined), g, ir.Constant(I, 0))
    return builder.shuffle_vector(s, ir.Constant(V, ir.Undefined), ir.Constant(ir.VectorType(I, 4), [0] * 4))


@intrinsic
def set(typingctx, y, g, x):
    def code(context, builder, sig, args):
        g_ = _spread(builder, args[1])
        r = [builder.fmul(g_, _load(builder, p), flags=FLAGS) for p in _at(context, builder, sig, args, 2)]
        for p, r_ in zip(_at(context, builder, sig, args, 0), r):
            builder.store(r_, p, align=8)
        return context.get_dummy_value()
    return types.void(y, types.float64, x), code


@intrinsic
def add(typingctx, y, g, x):
    def code(context, builder, sig, args):
        g_ = _spread(builder, args[1])
        for p, q in zip(_at(context, builder, sig, args, 0), _at(context, builder, sig, args, 2)):
            r = builder.fmul(g_, _load(builder, q), flags=FLAGS)
            builder.store(builder.fadd(_load(builder, p), r, flags=FLAGS), p, align=8)
        return context.get_dummy_value()
    return types.void(y, types.float64, x), code


@intrinsic
def fma(typingctx, y, a, b):
    def code(context, builder, sig, args):
        for p, q, s in zip(*(_at(context, builder, sig, args, i) for i in range(3))):
            r = builder.fmul(_load(builder, q), _load(builder, s), flags=FLAGS)
            builder.store(builder.fadd(_load(builder, p), r, flags=FLAGS), p, align=8)
        return context.get_dummy_value()
    return types.void(y, a, b), code


@intrinsic
def dot(typingctx, a, b):
    def code(context, builder, sig, args):
        r = [builder.fmul(_load(builder, p), _load(builder, q), flags=FLAGS)
             for p, q in zip(*(_at(context, builder, sig, args, i) for i in range(2)))]
        f = cgutils.get_or_insert_function(builder.module, ir.FunctionType(F, [F, V]), 'llvm.vector.reduce.fadd.v4f64')
        return builder.call(f, [ir.Constant(F, 0.0), builder.fadd(r[0], r[1], flags=FLAGS)], fastmath=FLAGS)
    return types.float64(a, b), code


def _local(number, F, *shape):
    n, t = [len(s) for s in shape], types.Array(number, len(shape), 'C')

    def code(context, builder, sig, args):
        ip, size, strides = context.get_value_type(types.intp), 8, []
        for k in reversed(n):
            strides.insert(0, ir.Constant(ip, size))
            size *= k
        with builder.goto_entry_block():
            p = builder.alloca(F, size=ir.Constant(ip, max(size // 8, 1)))
            p.align = 32
        a = context.make_array(t)(context, builder)
        populate_array(a, data=p, shape=[ir.Constant(ip, k) for k in n], strides=strides, itemsize=ir.Constant(ip, 8), meminfo=None)
        return a._getvalue()
    return t(*shape), code


@intrinsic
def local1(typingctx, i):
    return _local(types.float64, F, i)


@intrinsic
def local2(typingctx, i, j):
    return _local(types.float64, F, i, j)


@intrinsic
def local3(typingctx, i, j, k):
    return _local(types.float64, F, i, j, k)


@intrinsic
def ints2(typingctx, i, j):
    return _local(types.int64, ir.IntType(64), i, j)


# Numbers at the 8 nodes of a panel. On the CPU: arrays of 8. On the GPU every ray has 8 threads, one for each node: arrays of NODES = 1
NODES, QN = 8, (0,) * 8
nset, nadd, nfma, npart = set, add, fma, dot                        # as above; npart: a thread's part of the sum, for total
_f = njit(cache=True, _nrt=False, inline='always')


@_f
def node(i):
    """ the node of the place i of these arrays """
    return i


@_f
def place(j):
    """ the place of the node j (anywhere in the other threads) """
    return j


@_f
def at(x, j):
    """ x[j], j = node(i), of an array of 8 """
    return x[j]


@_f
def addat(x, j, a):
    x[j] += a


@_f
def total(t):
    """ the sum over the ray's threads """
    return t


@_f
def cast(t, j):
    """ the node j's t """
    return t


@_f
def gather(x, y):
    """ the numbers x of the nodes as an array of 8 (y is the place for it) """
    return x


@_f
def copy8(y, x):
    """ y = gather(x) """
    set(y, 1.0, x)


@_f
def share(x, j, y):
    """ y = x[j], x (8, 8) by the node of the row """
    set(y, 1.0, x[j])


@_f
def napply(y, a, x, R, C):
    """ y += a x R, x an array of 8, C = R^T """
    for j in range(8):
        add(y, a * x[j], R[j])


@intrinsic
def formula(typingctx, D, SP, x, out, mode):
    """ calls the compiled formula of a medium (fnes.analytic; its address is SP[14]) at x (len(D),): mode 0: out = v and its
        first and second derivatives, 2: v """
    d = len(D)

    def code(context, builder, sig, args):
        sp, xp, op = (context.make_array(sig.args[i])(context, builder, args[i]).data for i in (1, 2, 3))
        i64, p = ir.IntType(64), F.as_pointer()
        at = lambda q, k: builder.load(builder.gep(q, [ir.Constant(I, k)]))
        f = builder.inttoptr(builder.fptosi(at(sp, 14), i64), ir.FunctionType(ir.VoidType(), [p] + [F] * d + [p, i64]).as_pointer())
        builder.call(f, [sp] + [at(xp, k) for k in range(d)] + [op, args[4]])
        return context.get_dummy_value()
    return types.void(D, SP, x, out, types.int64), code
