"""
FNES's kernels are compiled by numba once on each machine, under a progress bar, and load from its disk cache afterwards: those of 2-D
models by the first `import fnes`, those of 3-D models by the first 3-D solver, those of the GPU by the first fit() or solve() on it; or by a
call of compile_kernels. With FNES_COMPILE=0 in the environment they compile where they are first used, without the bar.
"""
import contextlib
import functools
import hashlib
import os
import sys
from .progress import Bar

NUMBERS = 8                                                       # numbers of a heading, the default
KERNELS = {'cpu': 12, 'gpu': 4}                                   # how many compile (tests/test_fnes.py checks it) ..
OTHER = {'cpu': 2, 'gpu': 2}                                      # .. and how many of them again for headings of other sizes
_BUSY = []


def cache_base():
    """ <FNES_CACHE or ~/.cache/fnes>: the compiled kernels, and the code of velocity formulas """
    return os.environ.get('FNES_CACHE') or os.path.join(os.path.expanduser('~'), '.cache', 'fnes')


def compile_kernels(dim=2, numbers=NUMBERS, device='cpu'):
    """ Compile FNES's kernels now, for 2-D or 3-D models (dim = 2, 3 or (2, 3)), for heads of so many `numbers` (see FNES), for the
        device 'cpu' or 'gpu' (which needs the CPU's too). A machine needs this once: kernels that it has are left alone """
    dims = dim if isinstance(dim, (tuple, list)) else (dim,)
    if any(d not in (2, 3) for d in dims):
        raise ValueError(f'dim: 2 or 3, not {dim!r}')
    if isinstance(numbers, (tuple, list)) or numbers < 1:
        raise ValueError(f'numbers: one number, at least 1, not {numbers!r}')
    if device == 'gpu':
        gpu(required=True)
    elif device != 'cpu':
        raise ValueError(f"device: 'cpu' or 'gpu', not {device!r}")
    for d, q in [(d, q) for d in dims for q in dict.fromkeys((NUMBERS, int(numbers)) if device == 'cpu' else (int(numbers),))]:
        rec = os.path.join(cache_base(), version(), f'{device}-{d}-{q}')
        if _BUSY or os.path.exists(rec):
            continue
        _BUSY.append(d)
        what = f'kernels for {d}-D models' + (f' and heads of {q} numbers' if q != NUMBERS else '') + (' on the GPU' if device == 'gpu' else '')
        bar = Bar(f'FNES compiles its {what} on this machine: about a minute, this first time only.',
                  total=(KERNELS if q == NUMBERS else OTHER)[device], desc='compiling', unit=' kernels')
        try:
            _use(d, q, device, bar)
            os.makedirs(os.path.dirname(rec), exist_ok=True)
            open(rec, 'w').close()
        finally:
            _BUSY.clear()
            bar.close()


def first_use(dim, numbers=NUMBERS, device='cpu'):
    """ compile_kernels where a user would meet the compilation """
    if os.environ.get('FNES_COMPILE', '1') != '0':
        with contextlib.suppress(OSError):                          # no cache directory: they compile where they are first used
            compile_kernels(dim, numbers, device)


@functools.lru_cache(None)
def _gpu_problem():
    """ why numba.cuda and cupy cannot use a GPU here, or None """
    try:
        import cupy
        from numba import cuda
        cuda.current_context()
        cupy.linalg.eigh(cupy.eye(2))                               # with CUDA's libraries for linear algebra, which fit() uses
        from .core import gpu as _                                  # versions that our kernels cannot use are a problem too
    except Exception as e:
        return f'{type(e).__name__}: {e}'.splitlines()[0]


def gpu(required=False):
    """ is there a GPU that FNES can use? required: an error if not """
    if required and _gpu_problem():
        raise RuntimeError(f'no NVIDIA GPU with suitable numba-cuda and cupy: {_gpu_problem()}')
    return not _gpu_problem()


def _use(d, q, device, bar):
    """ a small problem that uses every kernel """
    import numpy as np
    from .core.heads import PANELS
    from .media import Grid
    from .solver import FNES
    x = np.indices((8,) * d).sum(0) / 8
    s = FNES(Grid(2 + 0.1 * np.sin(x), [0] * d, [1] * d), [0.1] * d, heads=2, numbers=q)
    if device == 'cpu':
        with _events(bar):
            r = s.fit(n_train=100, iters=2, progress=False, device='cpu').solve(np.full((2, d), 0.8), neighbours=1)
            r.rays(3), r.frechet()
            s = FNES(s.medium, heads=1, numbers=q)
            s.heads.theta[:] = 0                                    # (straight rays)
            s.solve([[0.2] * d + [0.8] * d], thorough=True)
        return
    from .core import gpu as G
    run, seen = G.run, set()

    def watched(kernel, *args):
        if kernel not in seen:
            bar.show(kernel.__name__)
        run(kernel, *args)
        if kernel not in seen:
            bar.step()
        seen.add(kernel)
    s.heads.theta[:], G.run = 0, watched                            # (straight rays)
    try:
        E = G.Rays(s.heads, s.medium.sample(100, s.xs), PANELS)
        A = s.heads.headings(E.Phi)
        E.times(A), E.terms(A[:, 0]), s.solve(np.full((2, d), 0.8), device='gpu')
    finally:
        G.run = run


@functools.lru_cache(None)
def version():
    """ what the compiled kernels depend on: their files, numba, Python and the processor, as 16 hex digits """
    import numba
    from llvmlite.binding import get_host_cpu_name
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'core')
    key = [d, sys.version, numba.__version__, get_host_cpu_name()]
    for sub in (d, os.path.join(d, 'gpu')):
        key += [(e.name, e.stat().st_mtime_ns, e.stat().st_size) for e in sorted(os.scandir(sub), key=lambda e: e.name) if e.name.endswith('.py')]
    return hashlib.sha256(repr(key).encode()).hexdigest()[:16]


@contextlib.contextmanager
def cache(config):
    """ what is decorated here keeps its compiled code in a folder of this version (numba by itself does not notice the change of a file
        from which a kernel takes functions); config: numba's, or numba.cuda's """
    old, config.CACHE_DIR = config.CACHE_DIR, os.path.join(cache_base(), version())
    try:
        yield
    finally:
        config.CACHE_DIR = old


@contextlib.contextmanager
def _events(bar):
    """ the bar follows numba's compilations (those inside another kernel's compilation are part of it) """
    from numba.core import event

    class Listener(event.Listener):
        depth = 0

        def on_start(self, e):
            if self.depth == 0:
                bar.show(getattr(getattr((e.data or {}).get('dispatcher'), 'py_func', None), '__name__', 'kernel'))
            self.depth += 1

        def on_end(self, e):
            self.depth -= 1
            if self.depth == 0:
                bar.step()
    with event.install_listener('numba:compile', Listener()):
        yield
