"""Small CPU projection gate. Synthetic token batches, no pretrained model."""
import json
from time import perf_counter_ns
import tracemalloc
import numpy as np
from axiom_gtc.guarded_projection import GuardedProjection, Evidence, quality


def run():
    rng = np.random.default_rng(10895)
    w = rng.normal(0, .1, (512, 64)).astype('f')
    w[:384] = rng.integers(-127, 128, (384, 64))/1024
    w[:384, 0] = 127/1024
    g = GuardedProjection(w)
    records, report = [], []
    for name in ('normal', 'uniform'):
        x = (rng.normal(size=(64, 64)) if name == 'normal' else rng.uniform(-2, 2, (64, 64))).astype('f')
        labels = rng.integers(len(w), size=len(x))
        dense = x @ w.T
        out, count = g.candidate(x)
        agreement, delta = quality(dense, out, labels)
        times = [[], []]
        for j in range(21):
            for i in (j%2, 1-j%2):
                start = perf_counter_ns()
                got = g.candidate(x)[0] if i else x @ w.T
                elapsed = (perf_counter_ns()-start)/1e6
                if not np.array_equal(got, out if i else dense):
                    raise ArithmeticError('unstable output')
                times[i].append(elapsed)
        tracemalloc.start()
        g.candidate(x)
        peak = tracemalloc.get_traced_memory()[1]+sum(a.nbytes for a in (g.w, g.q, g.scale, g.error))
        tracemalloc.stop()
        records.append(Evidence(g.workload(x), name, *map(tuple, times), agreement, delta, peak))
        report.append(dict(corpus=name, repaired=count, logits=out.size, agreement=agreement, nll_delta=delta,
                           traced_bytes=peak, median_speed=float(np.median(np.divide(*times))),
                           dense_ms=times[0], candidate_ms=times[1]))
    _, choice = g.apply(x, records, memory_limit=16*1024**2)
    return dict(route=choice, synthetic=True, shape=list(x.shape), reports=report)


if __name__ == '__main__':
    print(json.dumps(run(), allow_nan=False, indent=2))
