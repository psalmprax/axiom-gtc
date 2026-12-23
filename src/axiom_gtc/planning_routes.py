"""Measure reference and indexed planning on actual tasks, then route matching workloads."""
from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np
from .interval_policy import bounds, solve, replay


def workload(lo, hi, costs, depth, budget):
    # Shape alone hides workload differences. Preserve price profile and
    # bucket the average interval overlap as a cheap indication of search cost.
    spans = hi.astype(float).max(axis=1)-lo.astype(float).min(axis=1)
    widths = (hi.astype(float)-lo).mean(axis=1)
    fraction = np.divide(widths, spans, out=np.ones_like(widths), where=spans != 0)
    return (lo.shape, tuple(costs), depth, budget, min(9, int(10*fraction.mean())))


@dataclass(frozen=True)
class Route:
    key: tuple
    indexed: bool
    ratio: float
    tail_ratio: float
    wins: int
    trials: int


def checked(lo, hi, costs, depth, result):
    if result['status'] == 'solved':
        record = replay(lo, hi, costs, result['policy'], depth=depth)
        if record['cost'] != result['cost']:
            raise ArithmeticError('price disagreement')


def calibrate(lower, upper, prices, *, depth, budget, repeats=15):
    lo, hi = bounds(lower, upper)
    if type(repeats) is not int or not 5 <= repeats <= 101:
        raise ValueError('need 5..101 measured repetitions')
    times = np.zeros((2, repeats))
    expected = solve(lo, hi, prices, depth=depth, budget=budget)
    checked(lo, hi, prices, depth, expected)
    for k in range(repeats):
        for mode in (k%2, 1-k%2):
            start = perf_counter_ns()
            result = solve(lo, hi, prices, indexed=bool(mode), depth=depth, budget=budget)
            times[mode, k] = perf_counter_ns()-start
            if result != expected:
                raise ArithmeticError('indexed route changes answer, costs or visit count')
    a, b = times
    median = float(np.median(a/b))
    tail = float(np.percentile(a, 95)/np.percentile(b, 95))
    wins = int((a > b).sum())
    use = (median >= 1.25 and tail >= 1 and 5*wins >= 4*repeats)
    return Route(workload(lo, hi, prices, depth, budget), use, median, tail, wins, repeats)


def dispatch(lower, upper, prices, *, depth, budget, route=None):
    lo, hi = bounds(lower, upper)
    use = bool(route and route.indexed and route.key == workload(lo, hi, prices, depth, budget))
    result = solve(lo, hi, prices, depth=depth, budget=budget, indexed=use)
    checked(lo, hi, prices, depth, result)
    return result, 'indexed' if use else 'reference'
