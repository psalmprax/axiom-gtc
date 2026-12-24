"""Optional resident CUDA projection trial. Run with MAG-GRAV on PYTHONPATH."""
from hashlib import sha256
import json
from statistics import median
import numpy as np
from axiom_gtc.tile_cuda import fixture, projection


def run():
    try:
        import cupy as cp
    except ImportError as exc:
        return dict(status="unavailable", reason=str(exc), speedup=None)
    try:
        if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceCount() < 1:
            return dict(status="unavailable", reason="NVIDIA CUDA required", speedup=None)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        return dict(status="unavailable", reason=str(exc), speedup=None)

    from metrology.paired_latency import design, digest, decide
    stream = cp.cuda.get_current_stream()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    kernels = {b: cp.RawKernel(projection(b), "apply") for b in (1, 2, 4, 6, 8)}
    routes = [(b, threads) for b in kernels for threads in (64, 128, 256)]
    base, fixed = (1, 128), (6, 128)
    def measure(seed, order):
        q, scales, x, expected = fixture(seed)
        rows, n = x.shape
        cols = q.shape[1]
        w, s, a = map(cp.asarray, (q, scales, x))
        y = cp.empty_like(cp.asarray(expected))
        args = (w, s, a, y, np.int32(rows), np.int32(n), np.int32(cols))
        def evaluate(route):
            b, threads = route
            grid = ((cols+threads-1)//threads, (rows+b-1)//b)
            y.fill(cp.nan)
            kernels[b](grid, (threads,), args)
            if not np.array_equal(cp.asnumpy(y), expected):
                raise ArithmeticError("CUDA projection mismatch")
            start.record(stream)
            for _ in range(20):
                kernels[b](grid, (threads,), args)
            stop.record(stream)
            stop.synchronize()
            elapsed = round(cp.cuda.get_elapsed_time(start, stop)*1e6/20)
            out = cp.asnumpy(y)
            if elapsed <= 0 or not np.array_equal(out, expected):
                raise ArithmeticError("unscorable projection")
            return elapsed, sha256(out).hexdigest()
        return {r: evaluate(r) for r in order}

    calibration = {r: [] for r in routes}
    rng = np.random.default_rng(814)
    for i in range(8):
        rng.shuffle(routes)
        for r, (ns, _) in measure(i, routes).items():
            calibration[r].append(ns)
    trial = min((r for r in routes if r not in (base, fixed)), key=lambda r: median(calibration[r]))
    methods = dict(base=base, fixed=fixed, trial=trial)
    plan = design([str(i) for i in range(100, 124)], list(map(str, methods.values())), 318)
    lock = digest(plan)
    rows = []
    for key, order in zip(plan["inputs"], plan["orders"]):
        scores = measure(int(key), [methods[m] for m in order])
        rows.append(dict(input=key, order=order, ns={m:scores[r][0] for m,r in methods.items()},
                         output={m:scores[r][1] for m,r in methods.items()}))
    result = decide(plan, lock, rows)
    d = cp.cuda.Device()
    return dict(status="measured", device=str(cp.cuda.runtime.getDeviceProperties(d.id)["name"]),
                capability=d.compute_capability, cupy=cp.__version__,
                runtime=cp.cuda.runtime.runtimeGetVersion(), driver=cp.cuda.runtime.driverGetVersion(),
                plan=plan, commitment=lock, rows=rows, result=result,
                calibration={str(k): v for k,v in calibration.items()})


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(2 if report["status"] == "unavailable" else 0)
