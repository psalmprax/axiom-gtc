"""Calibrate on MAG-GRAV and check held-out permutations, then scale binary diagnostics."""
from dataclasses import asdict
import json
from time import perf_counter
import numpy as np
from axiom_gtc.hierarchical_design import plan
from axiom_gtc.planning_routes import calibrate, dispatch
from bench_interval_planner import scenarios


def run():
    report = []
    rng = np.random.default_rng(312035)
    for name, lo, hi, costs, depth in scenarios():
        opts = dict(depth=depth, budget=2000000)
        route = calibrate(lo, hi, costs, **opts)
        results = []
        for i in range(5):
            order = rng.permutation(lo.shape[1])
            a, b = lo[:, order], hi[:, order]
            times, values = {}, []
            for fast in (i%2, 1-i%2):
                start = perf_counter()
                r, mode = dispatch(a, b, costs, route=route if fast else None, **opts)
                times[fast] = perf_counter()-start
                values.append(r)
            if values[0] != values[1]:
                raise ArithmeticError('permuted task differs')
            results.append(times[0]/times[1])
        info = asdict(route)
        del info['key']
        report.append(dict(name=name, calibration=info, permuted_ratios=results,
                           median=float(np.median(results))))
    scale = []
    for bits in (7, 9, 10):
        x = np.arange(2**bits) >> np.arange(bits)[:, None] & 1
        start = perf_counter()
        r = plan(x, x, [1]*bits, depth=bits, leaf=8)
        if r['cost'] != bits:
            raise ArithmeticError('binary design failed')
        scale.append(dict(states=2**bits, cost=r['cost'], seconds=perf_counter()-start,
                          cells=r['cells'], visits=r['visits']))
    return dict(cpu=report, binary=scale)


if __name__ == '__main__':
    print(json.dumps(run(), allow_nan=False, indent=2))
