"""CUDA acceptance test. Missing hardware is distinct from a failed benchmark."""
from functools import partial
import json
from statistics import median
import time
import numpy as np
from axiom_gtc.interval_policy import bounds, broadcast_masks, cuda_masks


def validate(actual, expected):
    if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
        raise ArithmeticError("mask mismatch, refusing to score")


def gate(ratios):
    if len(ratios) < 15 or not all(np.isfinite(v) and v > 0 for v in ratios):
        raise ValueError('invalid timings')
    return dict(median_speedup=median(ratios), wins=sum(v > 1 for v in ratios),
                passed=bool(median(ratios) >= 1.25 and sum(v > 1 for v in ratios)*5 >= 4*len(ratios)))


def case(cp, m, n, *, tiled=False):
    rng = np.random.default_rng(m*71+n)
    lo = rng.integers(-12, 12, size=(m, n), dtype=np.int32)
    hi = lo + rng.integers(0, 8, size=lo.shape, dtype=np.int32)
    lo[0], hi[0] = -2**31, 2**31-1
    lo, hi = bounds(lo, hi)
    expected = broadcast_masks(lo, hi)
    args = cp.asarray(lo), cp.asarray(hi)
    stream = cp.cuda.get_current_stream()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    methods = [partial(broadcast_masks, xp=cp), partial(cuda_masks, tiled=tiled)]
    if tiled:
        methods.append(cuda_masks)
    cold = []
    for f in methods:
        stream.synchronize()
        t = time.perf_counter_ns()
        out = cp.asnumpy(f(cp.asarray(lo), cp.asarray(hi)))
        cold.append((time.perf_counter_ns()-t)/1000)
        validate(out, expected)
        for _ in range(3):
            validate(cp.asnumpy(f(*args)), expected)

    def measure(f, resident):
        if resident:
            start.record(stream)
            batch = [f(*args) for _ in range(20)]
            stop.record(stream)
            stop.synchronize()
            elapsed = cp.cuda.get_elapsed_time(start, stop)*1000/20
            for out in batch:
                validate(cp.asnumpy(out), expected)
        else:
            stream.synchronize()
            t = time.perf_counter_ns()
            out = cp.asnumpy(f(cp.asarray(lo), cp.asarray(hi)))
            elapsed = (time.perf_counter_ns()-t)/1000
            validate(out, expected)
        return elapsed

    result = dict(actions=m, states=n, tiled=tiled, first_call_us=cold)
    for name, resident in [('resident', True), ('round_trip', False)]:
        times = [[] for _ in methods]
        for j in range(21):
            for k in range(len(methods)):
                i = (j+k) % len(methods)
                times[i].append(measure(methods[i], resident))
        ratios = [a/b for a, b in zip(times[0], times[1])]
        result[name] = dict(cupy_us=times[0], kernel_us=times[1], **gate(ratios))
        if tiled:
            old = gate([a/b for a, b in zip(times[2], times[1])])
            result[name].update(original_us=times[2], against_original=old)
            result[name]['passed'] &= old['passed']
    return result


def run():
    try:
        import cupy as cp
    except ImportError as exc:
        return dict(status='unavailable', reason=str(exc), speedup=None)
    try:
        if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceCount() < 1:
            return dict(status='unavailable', reason='requires NVIDIA CUDA', speedup=None)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        return dict(status='unavailable', reason=str(exc), speedup=None)
    device = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    # Include partial warps, all bits set, state 63 and non-multiple row counts.
    results = [case(cp, m, n) for m, n in [(5, 1), (17, 31), (33, 32), (7, 33),
                                          (128, 24), (256, 64), (4096, 64)]]
    accepted = all(case[metric]['passed'] for case in results[-3:]
                   for metric in ('resident', 'round_trip'))
    challengers = [case(cp, m, n, tiled=True) for m, n in
                   [(17, 7), (259, 8), (4093, 16), (128, 24), (257, 32)]]
    return dict(status='accepted' if accepted else 'below_target', device=str(props['name']),
                tiled_trials=challengers,
                capability=device.compute_capability, cupy=cp.__version__,
                runtime=cp.cuda.runtime.runtimeGetVersion(), driver=cp.cuda.runtime.driverGetVersion(),
                cases=results)


if __name__ == '__main__':
    report = run()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(dict(accepted=0, below_target=1, unavailable=2)[report['status']])
