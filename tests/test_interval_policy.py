import importlib.util
from pathlib import Path
import unittest
import numpy as np
from axiom_gtc.interval_policy import bounds, broadcast_masks, solve, replay, choose

spec = importlib.util.spec_from_file_location('interval_device',
        Path(__file__).resolve().parents[1]/'benchmarks'/'interval_device.py')
device = importlib.util.module_from_spec(spec)
spec.loader.exec_module(device)


def brute(lo, hi, costs, live, depth):
    if len(live) <= 1:
        return 0
    best = float('inf')
    if depth:
        for a in range(len(costs)):
            groups = {tuple(i for i in live if lo[a, i] <= x <= hi[a, i]) for x in range(-2, 7)}
            if live not in groups:
                value = max(brute(lo, hi, costs, g, depth-1) for g in groups)
                best = min(best, costs[a]+value)
    return best


class Policies(unittest.TestCase):
    def test_brute(self):
        rng = np.random.default_rng(11634)
        for _ in range(120):
            lo = rng.integers(-2, 4, size=(4, 6))
            hi = lo+rng.integers(0, 4, size=lo.shape)
            costs = rng.integers(1, 7, size=4).tolist()
            expected = brute(lo, hi, costs, tuple(range(6)), 3)
            result = solve(lo, hi, costs)
            if np.isinf(expected):
                self.assertEqual(result['status'], 'infeasible_at_depth')
            else:
                self.assertEqual(result['cost'], expected)
                self.assertEqual(replay(lo, hi, costs, result['policy'], depth=3)['cost'], expected)

    def test_six_steps_or_expensive_direct_read(self):
        x = np.arange(64)
        a = np.array([(x>>i)&1 for i in range(6)]+[x])
        costs = [1]*6+[10]
        self.assertEqual(solve(a, a, costs, depth=5)['cost'], 10)
        plan = solve(a, a, costs, depth=6)
        self.assertEqual(plan['cost'], 6)
        self.assertEqual(replay(a, a, costs, plan['policy'], depth=6)['readings'], 6)
        self.assertEqual(solve(a, a, costs, budget=1)['status'], 'unresolved')
        plan['policy']['branches'].clear()
        with self.assertRaises(ValueError):
            replay(a, a, costs, plan['policy'], depth=6)

    def test_endpoints(self):
        self.assertEqual(solve([[0, 3]], [[3, 5]], [1])['status'], 'infeasible_at_depth')
        self.assertEqual(solve([[0]], [[0]], [1], depth=0)['cost'], 0)
        for args in [([[0]], [[-1]]), ([[2**31]], [[2**31]]), ([[0.]], [[1]]), ([[]], [[]])]:
            with self.assertRaises(ValueError):
                bounds(*args)
        with self.assertRaises(ValueError):
            choose({}, 0)

    def test_mask_oracle(self):
        rng = np.random.default_rng(6)
        for n in (1, 2, 23, 31, 32, 33, 63, 64):
            lo = rng.integers(-5, 5, size=(7, n))
            hi = lo + rng.integers(0, 5, size=(7, n))
            want = [[sum(1 << i for i, (a, b) in enumerate(zip(l, h)) if a <= x <= b)
                     for x in l] for l, h in zip(lo, hi)]
            self.assertEqual(broadcast_masks(lo, hi).tolist(), want)

    def test_gate(self):
        with self.assertRaises(ArithmeticError):
            device.validate(np.array([1]), np.array([0]))
        self.assertFalse(device.gate([2.]*14+[.5]*7)['passed'])
        self.assertTrue(device.gate([1.3]*21)['passed'])
        with self.assertRaises(ValueError):
            device.gate([float('nan')]*21)

    @unittest.skipUnless(importlib.util.find_spec("cupy"), "requires CuPy")
    def test_device(self):
        r = device.run()
        if r['status'] == 'unavailable':
            self.skipTest(r['reason'])
        self.assertEqual(len(r['cases']), 7)
