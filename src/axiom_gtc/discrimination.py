"""Opt-in experiment scoring for exact labels or overlapping uncertainty intervals.

Each row holds one prediction per hypothesis. The score is the largest
set consistent with one measurement, then the number of indistinguishable
unordered pairs. Integer coordinates, closed intervals, stable first ties.
NumPy is an optional dependency. Compilation only occurs by explicit request.
"""
from functools import lru_cache
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


_CPU = r"""
#include <stdint.h>
void scores(const int32_t *x, const uint32_t *d, uint32_t *out, int m, int n) {
    for (int r = 0; r < m; ++r, x += n) {
        uint32_t worst = 0, pairs = 0;
        int left = 0;
        for (int j = 0; j < n; ++j) {
            while ((int64_t)x[j] - x[left] > d[r]) ++left;
            uint32_t span = (uint32_t)(j - left);
            if (span + 1 > worst) worst = span + 1;
            pairs += span;
        }
        out[2*r] = worst;
        out[2*r+1] = pairs;
    }
}
"""

# Keep the per-lane arithmetic testable on a CPU without CUDA.
_SPAN = r"""
INLINE unsigned span(const int *x, unsigned j, unsigned diameter) {
    unsigned lo = 0, hi = j;
    long long floor = (long long)x[j] - diameter;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if ((long long)x[mid] < floor) lo = mid + 1;
        else hi = mid;
    }
    return j - lo;
}
"""
_CUDA = "#define INLINE __device__ __forceinline__\n" + _SPAN + r"""
extern "C" __global__ void score_rows(const int *x, const unsigned *d,
                                     unsigned *out, unsigned n) {
    extern __shared__ int tile[];
    __shared__ unsigned maxima[8], totals[8];
    const unsigned r = blockIdx.x, t = threadIdx.x, width = blockDim.x;
    const unsigned lane = t % 32, warp = t / 32;
    for (unsigned j = t; j < n; j += width) tile[j] = x[r*n+j];
    __syncthreads();
    unsigned high = 0, sum = 0;
    for (unsigned j = t; j < n; j += width) {
        unsigned v = span(tile, j, d[r]);
        high = max(high, v + 1);
        sum += v;
    }
    for (int s = 16; s; s >>= 1) {
        high = max(high, __shfl_down_sync(0xffffffff, high, s));
        sum += __shfl_down_sync(0xffffffff, sum, s);
    }
    if (!lane) { maxima[warp] = high; totals[warp] = sum; }
    __syncthreads();
    if (!warp) {
        high = lane < width/32 ? maxima[lane] : 0;
        sum = lane < width/32 ? totals[lane] : 0;
        for (int s = 16; s; s >>= 1) {
            high = max(high, __shfl_down_sync(0xffffffff, high, s));
            sum += __shfl_down_sync(0xffffffff, sum, s);
        }
        if (!lane) { out[2*r] = high; out[2*r+1] = sum; }
    }
}
"""
CUDA_PLANS = ("cuda-64", "cuda-128", "cuda-256")


@lru_cache(maxsize=1)
def _cpu():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "scores.so"
        subprocess.run(["cc", "-O3", "-std=c99", "-shared", "-fPIC", "-x", "c",
                        "-", "-o", os.fspath(lib)], input=_CPU, text=True, timeout=60, check=True)
        fn = ctypes.CDLL(os.fspath(lib)).scores
    ptr = np.ctypeslib.ndpointer
    fn.argtypes = [ptr(np.int32, 2, flags="C_CONTIGUOUS"),
                   ptr(np.uint32, 1, flags="C_CONTIGUOUS"),
                   ptr(np.uint32, 2, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int]
    fn.restype = None
    return fn


@lru_cache(maxsize=1)
def _cuda():
    import cupy as cp
    return cp.RawKernel(_CUDA, "score_rows")


def _array(values, rank, lo, hi, dtype):
    a = np.asarray(values)
    if a.ndim != rank or not a.size or a.dtype.kind not in "iu":
        raise ValueError("integer coordinates required")
    if int(a.min()) < lo or int(a.max()) > hi:
        raise ValueError("coordinate outside supported range")
    return np.require(a, dtype=dtype, requirements=["C", "A"])


def scores(predictions, diameters, *, plan="numpy"):
    """Return one (worst multiplicity, pair count) per experiment.

    Use diameter 0 for discrete predictions. For a common symmetric error
    radius within a row use twice that radius, in the same integer units.
    CPU paths include sorting. CUDA sorts on device and returns host results.
    """
    if plan not in ("numpy", "batched", "cpu") + CUDA_PLANS:
        raise ValueError("unknown plan")
    a = _array(predictions, 2, -(2**31), 2**31-1, np.int32)
    d = _array(diameters, 1, 0, 2**32-1, np.uint32)
    m, n = a.shape
    if len(d) != m or m > 65535 or n > 4096 or a.size > 2**24:
        raise ValueError("shape outside kernel budget")
    out = np.empty((m, 2), dtype=np.uint32)
    if plan in CUDA_PLANS:
        import cupy as cp
        width = int(plan.split("-")[1])
        data = cp.sort(cp.asarray(a), axis=1)
        radius = cp.asarray(d)
        result = cp.empty((m, 2), dtype=cp.uint32)
        _cuda()((m,), (width,), (data, radius, result, np.uint32(n)), shared_mem=n*4)
        result.get(out=out, blocking=True)
    else:
        data = np.sort(a, axis=1)
        if plan == "cpu":
            _cpu()(data, d, out, m, n)
        elif plan == "batched":
            # Use disjoint signed 64-bit coordinate bands to handle the
            # entire ragged set of lower bounds in one searchsorted.
            offset = np.arange(m, dtype=np.int64)[:, None] << 34
            labels = offset + data
            left = np.searchsorted(labels.ravel(), labels - d[:, None].astype(np.int64))
            spans = np.arange(a.size).reshape(a.shape) - left
            out[:, 0] = 1 + spans.max(axis=1)
            out[:, 1] = spans.sum(axis=1)
        else:
            index = np.arange(n)
            for i, row in enumerate(data):
                left = np.searchsorted(row, row.astype(np.int64)-int(d[i]))
                spans = index - left
                out[i] = (1 + spans.max(), spans.sum())
    return tuple(map(tuple, out.tolist()))


def choose(predictions, diameters, *, plan="numpy"):
    table = scores(predictions, diameters, plan=plan)
    return min(range(len(table)), key=table.__getitem__)


def resident(sorted_rows, diameters, *, width=128):
    """Prepare a stream-local launch for repeat scoring of an immutable batch.

    Validation synchronizes once. The caller retains the device arrays and
    must keep their contents, shape and device unchanged until completion.
    The returned callable overwrites the same output on each invocation.
    """
    import cupy as cp
    x, d = sorted_rows, diameters
    device = cp.cuda.Device().id
    if (type(width) is not int or width not in (64, 128, 256)
            or not isinstance(x, cp.ndarray) or not isinstance(d, cp.ndarray)
            or x.dtype != cp.int32 or d.dtype != cp.uint32 or x.ndim != 2 or d.shape != (x.shape[0],)
            or not x.flags.c_contiguous or not d.flags.c_contiguous
            or x.device.id != device or d.device.id != device
            or not 1 <= x.shape[0] <= 65535 or not 1 <= x.shape[1] <= 4096 or x.size > 2**24
            or x.data.ptr % 4 or d.data.ptr % 4):
        raise ValueError("invalid device batch")
    if bool((x[:, 1:] < x[:, :-1]).any()):
        raise ValueError("resident rows must be sorted")
    m, n = x.shape
    out = cp.empty((m, 2), dtype=cp.uint32)
    stream = cp.cuda.get_current_stream()
    args = (x, d, out, np.uint32(n))
    kernel = _cuda()

    def launch():
        if cp.cuda.Device().id != device or cp.cuda.get_current_stream().ptr != stream.ptr:
            raise RuntimeError("changed device or stream")
        kernel((m,), (width,), args, shared_mem=n*4, stream=stream)
        return out

    return launch
