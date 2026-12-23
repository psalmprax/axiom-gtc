"""Batch-one synthetic projection, independent calibration and validation inputs."""
from dataclasses import asdict
import json
import platform
from time import perf_counter
import numpy as np
from axiom_gtc.half_decode import choose


def run(rows=16384, dim=1024):
    rng = np.random.default_rng(70500)
    weights = rng.standard_normal((rows, dim), dtype=np.float32)/np.float32(dim**.5)
    def inputs(seed):
        g = np.random.default_rng(seed)
        return {'normal': (g.standard_normal((48, dim), dtype=np.float32), g.integers(rows, size=48)),
                'uniform': (g.uniform(-1.5, 1.5, (48, dim)).astype('f'), g.integers(rows, size=48))}
    start = perf_counter()
    candidate, evidence = choose(weights, inputs(55102), inputs(89140))
    setup = perf_counter()-start
    first, held = evidence['calibration'], evidence['validation']
    def report(e):
        return dict(**asdict(e), ratio=float(np.median(np.divide(e.dense_ms, e.candidate_ms))),
                    passed=bool(e.passes(weights.nbytes-1)))
    passed = candidate is not None
    return dict(shape=list(weights.shape), architecture=platform.machine(), numpy=np.__version__,
                synthetic=True, calibration_seconds=setup, dense_weight_bytes=weights.nbytes,
                packed_weight_bytes=weights.size*2, admitted=passed, status=evidence['status'],
                calibration=list(map(report, first)), validation=list(map(report, held)))


if __name__ == '__main__':
    print(json.dumps(run(), allow_nan=False, indent=2))
