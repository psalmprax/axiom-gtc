"""Cross-check every output, then compare median host-to-host cost on held-out rows."""
import argparse
from bisect import bisect_left
import hashlib
import json
import platform
from statistics import median
import time

import numpy as np
from axiom_gtc.discrimination import scores, resident, CUDA_PLANS, _CUDA, _CPU


def reference(x, d):
    answer = []
    for row, gap in zip(x.tolist(), d.tolist()):
        row.sort()
        sizes = [i - bisect_left(row, a-gap) for i, a in enumerate(row)]
        answer.append((max(sizes)+1, sum(sizes)))
    return tuple(answer)


def device_trials(x, d, ref):
    import cupy as cp
    batch, gaps = cp.sort(cp.asarray(x), axis=1), cp.asarray(d)
    tasks = {w: resident(batch, gaps, width=w) for w in (64, 128, 256)}
    samples = {w: [] for w in tasks}
    for sweep in range(10):
        choices = list(tasks)
        j = sweep % len(tasks)
        for width in choices[j:]+choices[:j]:
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            result = tasks[width]()
            end.record()
            end.synchronize()
            if not np.array_equal(result.get(), ref):
                raise ArithmeticError("resident mismatch")
            if sweep:
                samples[width].append(cp.cuda.get_elapsed_time(start, end)*1000)
    return {f"cuda-{w}": {"median_us": median(ts), "us": ts} for w, ts in samples.items()}


def run(cuda=False):
    plans = ("numpy", "batched", "cpu") + (CUDA_PLANS if cuda else ())
    device = None
    if cuda:
        import cupy
        dev = cupy.cuda.Device()
        rt = cupy.cuda.runtime
        device = dict(name=str(rt.getDeviceProperties(dev.id)["name"]), cupy=cupy.__version__,
                      driver=rt.driverGetVersion(), runtime=rt.runtimeGetVersion())
    rng = np.random.default_rng(952312)
    report = dict(platform=platform.platform(), numpy=np.__version__, gpu=device,
                  code_sha256=hashlib.sha256((_CPU+_CUDA).encode()).hexdigest(), runs=[])
    for m, n in [(64, 8), (512, 96), (1024, 512), (128, 4096)]:
        row = dict(shape=[m, n])
        for stage in ("calibration", "heldout"):
            x = rng.integers(-2*n, 2*n+1, size=(m, n), dtype=np.int32)
            d = rng.integers(0, n, size=m, dtype=np.uint32)
            d[::2] = 0
            ref = reference(x, d)
            samples = {p: [] for p in plans}
            for repeat in range(10):
                k = repeat % len(plans)
                for p in plans[k:]+plans[:k]:
                    start = time.perf_counter_ns()
                    got = scores(x, d, plan=p)
                    elapsed = time.perf_counter_ns()-start
                    if got != ref:
                        raise ArithmeticError(p)
                    samples[p].append(elapsed)
            row[stage] = {p: {"first_ns": t[0], "median_ns": median(t[1:]), "ns": t[1:]}
                          for p, t in samples.items()}
            if cuda:
                trials = device_trials(x, d, ref)
                row[stage+"_device_only"] = trials
                if stage == "calibration":
                    row["selected_device"] = min(trials, key=lambda p: trials[p]["median_us"])
            if stage == "calibration":
                row["selected"] = min(plans, key=lambda p: row[stage][p]["median_ns"])
        report["runs"].append(row)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    print(json.dumps(run(parser.parse_args().cuda), indent=2))
