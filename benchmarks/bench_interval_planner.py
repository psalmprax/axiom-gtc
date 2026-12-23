"""Measure full planning, including mask creation and index setup, outside compilation."""
from itertools import product
from statistics import median
import json
from time import perf_counter_ns
import numpy as np
from axiom_gtc.interval_policy import solve, replay
from omega.phase_policy import RADII
from omega.phase_robustness import ensemble, boxes
from omega.phase_design import STATES, HERE
from omega.drive_off_calibration import RATES, design, verify_calibration
from interval_native import engine


def scenarios():
    with (HERE/'phase_design_results.json').open() as f:
        data = np.asarray(json.load(f)['predictions'])
    radius = np.array(RADII)[:, None]
    yield 'nominal', data-radius, data+radius, [1]*128, 3
    yield 'priced', data-radius, data+radius, [1, 2, 1, 5]*32, 4
    calibration = design(.02, .001)
    verify_calibration(calibration, .02)
    grid = np.array(list(product((-1, 0, 1), repeat=3)))*[.06, .02, 5.]
    coupled, _ = ensemble(grid, .04)
    lo, hi = boxes(coupled, 250, guard=True)
    label = np.array([RATES.index(loss) for _, loss in STATES])
    yield 'calibrated', np.vstack((lo, label)), np.vstack((hi, label)), [1]*128+[2], 3


def run():
    report = []
    with engine() as kernels:
        native = list(kernels)[-1]
        variants = {'original': {}, 'native': {'backend': kernels[native]},
                    'indexed': {'indexed': True}, 'both': {'indexed': True, 'backend': kernels[native]}}
        for name, a, b, costs, d in scenarios():
            expected = solve(a, b, costs, depth=d, budget=2000000)
            if expected['status'] != 'solved':
                raise ArithmeticError('scenario needs an explicit solution')
            checked = replay(a, b, costs, expected['policy'], depth=d)
            if expected['cost'] != checked['cost']:
                raise ArithmeticError('verification failed')
            times = {key: [] for key in variants}
            for repeat in range(9):  # warm up each path once, then two rotations
                keys = list(variants)
                i = repeat % len(keys)
                for key in keys[i:]+keys[:i]:
                    start = perf_counter_ns()
                    result = solve(a, b, costs, depth=d, budget=2000000, **variants[key])
                    elapsed = (perf_counter_ns()-start)/1e6
                    if result != expected:
                        raise ArithmeticError((name, key, result, expected))
                    if repeat:
                        times[key].append(elapsed)
            med = {key: median(series) for key, series in times.items()}
            report.append(dict(case=name, native=native, visits=expected['visits'],
                               first=expected['policy']['action'], replay=checked,
                               milliseconds=times, medians=med,
                               speedup={k: med['original']/v for k, v in med.items()}))
    return report


if __name__ == '__main__':
    print(json.dumps(run(), allow_nan=False, indent=2))
