"""Empirical, opt-in CPU decode projection. Dense weights are not retained here."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from .guarded_projection import Evidence, quality


@lru_cache(maxsize=1)
def _load():
    with TemporaryDirectory() as work:
        lib = Path(work)/'decode.so'
        src = Path(__file__).with_suffix('.c')
        subprocess.run(['cc', '-shared', '-fPIC', '-std=c11', '-O3', '-Wall', '-Wextra',
                        '-Werror', str(src), '-o', str(lib)], check=True)
        module = c.CDLL(str(lib))
    if not module.supported():
        raise RuntimeError('requires AVX512F, FMA and F16C')
    ptr = np.ctypeslib.ndpointer
    module.project.argtypes = [ptr(np.float16, 2, flags=('C_CONTIGUOUS','ALIGNED')),
                               ptr(np.float32, 1, flags=('C_CONTIGUOUS','ALIGNED')),
                               ptr(np.float32, 1, flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE')),
                               c.c_size_t, c.c_size_t]
    module.project.restype = c.c_int
    return module


class HalfDecode:
    def __init__(self, weights):
        w = np.asarray(weights)
        if (w.dtype != np.float32 or w.ndim != 2 or not w.size or not w.flags.c_contiguous or w.shape[1] > 65536
                or w.shape[0] > 1048576 or not np.isfinite(w).all()
                or w.max() > 65504 or w.min() < -65504):
            raise ValueError('unsupported weights')
        self._lib = _load()
        self._weights = w.astype(np.float16, order='C')
        self._weights.flags.writeable = False

    @property
    def nbytes(self):
        return self._weights.nbytes

    def __call__(self, x):
        w = self._weights
        if (not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.shape != (w.shape[1],)
                or not np.isfinite(x).all()):
            raise ValueError('expected a finite float32 vector')
        x = np.require(x, requirements=['A','C'])
        out = np.empty(w.shape[0], dtype=np.float32)
        if self._lib.project(w, x, out, *w.shape) != 0 or not np.isfinite(out).all():
            raise ArithmeticError('projection failed')
        return out


def evaluate(weights, kernel, examples, labels, name):
    """Time both orders on distinct vectors. Score every timed output."""
    from time import perf_counter_ns
    if len(examples) < 15 or len(examples) != len(labels):
        raise ValueError('need at least 15 labelled vectors')
    dense_time, packed_time, dense, packed = [], [], [], []
    for i, x in enumerate(examples):
        for method in (i%2, 1-i%2):
            start = perf_counter_ns()
            if method:
                y = kernel(x)
            else:
                y = weights @ x
            delay = (perf_counter_ns()-start)/1e6
            (packed_time if method else dense_time).append(delay)
            (packed if method else dense).append(y)
    agree, delta = quality(dense, packed, labels)
    # Weight-only comparison. Input and output have the same size on both routes.
    return Evidence(('cpu-fp16', weights.shape), name, tuple(dense_time), tuple(packed_time),
                    agree, delta, kernel.nbytes)


def _check_batches(weights, calibration, validation):
    from hashlib import sha256
    seen=set()
    if min(len(calibration),len(validation))<2:
        raise ValueError('two independent batches at both stages required')
    for bank in (calibration,validation):
        for name,(x,y) in bank.items():
            if (not name or not isinstance(x,np.ndarray) or x.dtype!=np.float32
                    or x.ndim!=2 or len(x)<15 or x.shape[1]!=weights.shape[1]
                    or len(y)!=len(x) or not np.isfinite(x).all()):
                raise ValueError('invalid calibration or validation batch')
            for row in x:
                pin=sha256(row.tobytes()).digest()
                if pin in seen:
                    raise ValueError('reused calibration or validation activation')
                seen.add(pin)


def choose(weights, calibration, validation):
    """Check all four independent batches before returning a packed candidate.

    The caller retains the original weights for dense fallback; on successful
    admission the caller may release them. Report stored weight bytes only.
    A machine without the required ISA gets a dense selection.
    """
    _check_batches(weights,calibration,validation)
    try:
        candidate=HalfDecode(weights)
    except (RuntimeError,FileNotFoundError):
        return None,dict(status='unavailable',calibration=[],validation=[])
    first=[evaluate(weights,candidate,x,y,name) for name,(x,y) in calibration.items()]
    held=[evaluate(weights,candidate,x,y,name) for name,(x,y) in validation.items()]
    accepted=all(e.passes(weights.nbytes-1) for e in first+held)
    return candidate if accepted else None,dict(status='admitted' if accepted else 'dense',
                                                calibration=first,validation=held)
