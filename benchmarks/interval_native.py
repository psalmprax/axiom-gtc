"""AXIOM-GTC CPU challenger for interval masks. No implicit GPU estimates."""
import ctypes as ct
from contextlib import contextmanager
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns
import numpy as np
from axiom_gtc.interval_policy import bounds, broadcast_masks

NAMES = ('scalar', 'avx2', 'avx512')


@contextmanager
def engine():
    """Compile the adjacent trusted source once. Inputs must pass bounds() first."""
    with tempfile.TemporaryDirectory() as work:
        lib = Path(work)/'masks.so'
        subprocess.run(['cc', '-std=c11', '-O3', '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared',
                        str(Path(__file__).with_name('interval.c')), '-o', str(lib)], check=True)
        module = ct.CDLL(str(lib))
        i32 = np.ctypeslib.ndpointer(np.int32, ndim=2, flags=('C_CONTIGUOUS', 'ALIGNED'))
        u64 = np.ctypeslib.ndpointer(np.uint64, ndim=2, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
        module.compute.argtypes = [ct.c_int, i32, i32, u64, ct.c_int, ct.c_int]
        module.compute.restype = ct.c_int
        module.level.argtypes = []
        module.level.restype = ct.c_int
        def call(lo, hi, path):
            if lo.shape != hi.shape or lo.ndim != 2 or not 1 <= lo.shape[1] <= 64 or not 1 <= lo.shape[0] <= 4096:
                raise ValueError('invalid shape')
            result = np.empty(lo.shape, dtype=np.uint64)
            if module.compute(path, lo, hi, result, *lo.shape) != 0:
                raise ValueError('unsupported CPU path')
            return result
        yield {name: (lambda a, b, j=j: call(a, b, j)) for j, name in enumerate(NAMES[:module.level()+1])}


def packed(lo, hi):
    phase = lo[:, :, None]
    matches = (lo[:, None, :] <= phase) & (phase <= hi[:, None, :])
    digits = np.packbits(matches, axis=-1, bitorder='little')
    if digits.shape[-1] < 8:
        digits = np.pad(digits, ((0, 0), (0, 0), (0, 8-digits.shape[-1])))
    return digits.view('<u8')[:, :, 0].astype(np.uint64, copy=False)


def case(seed, m, n):
    rng = np.random.default_rng(seed)
    lo = rng.integers(-1000, 1000, (m, n), dtype=np.int32)
    hi = lo+rng.integers(0, 600, (m, n), dtype=np.int32)
    lo[0], hi[0] = -2**31, 2**31-1
    lo[1, 0], hi[1, 0] = 2**31-1, 2**31-1
    lo[1, 1:], hi[1, 1:] = 0, 0
    return bounds(lo, hi)


def run():
    report = dict(platform=platform.machine(), numpy=np.__version__, gpu_run=False, cases=[])
    with engine() as functions:
        functions['packed'] = packed
        for n in range(1, 65):
            lo, hi = case(142+n, 7, n)
            expected = broadcast_masks(lo, hi)
            for fn in functions.values():
                np.testing.assert_array_equal(fn(lo, hi), expected)
        report['widths_verified'] = 64
        functions['broadcast'] = broadcast_masks
        for m, n in [(128, 24), (256, 64), (4096, 64)]:
            data = case(m*n+9, m, n)
            ref = broadcast_masks(*data)
            # All paths see the same prevalidated, aligned contiguous arrays.
            # Include Python invocation, allocation and result construction.
            for fn in functions.values():
                np.testing.assert_array_equal(fn(*data), ref)
            times = {name: [] for name in functions}
            keys = list(functions)
            for r in range(15):
                i = r%len(keys)
                for name in keys[i:]+keys[:i]:
                    fn = functions[name]
                    start = perf_counter_ns()
                    out = fn(*data)
                    elapsed = (perf_counter_ns()-start)/1000
                    np.testing.assert_array_equal(out, ref)
                    times[name].append(elapsed)
            med = {name: median(samples) for name, samples in times.items()}
            report['cases'].append(dict(actions=m, states=n, median_us=med, times_us=times,
                                        winner=min(med, key=med.get)))
    return report


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
