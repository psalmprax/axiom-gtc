import unittest
import numpy as np
from axiom_gtc.hierarchical_design import check, plan, overlaps
from axiom_gtc.interval_policy import solve, _maximal, broadcast_masks


class Hierarchy(unittest.TestCase):
    def test_scales(self):
        for bits in (7, 9, 10):
            x = np.arange(2**bits) >> np.arange(bits)[:, None] & 1
            c = [1]*bits
            r = plan(x, x, c, depth=bits, leaf=8)
            self.assertEqual(r['cost'], bits)
            self.assertEqual(check(x, x, c, r['policy'], depth=bits)['cost'], bits)
            with self.assertRaises(ValueError):
                check(x, x, c, r['policy'], depth=bits-1)
            self.assertEqual(plan(x, x, c, depth=bits, budget=1)['status'], 'unresolved')

    def test_sweep(self):
        rng = np.random.default_rng(16)
        for _ in range(120):
            a = rng.integers(-4, 6, (5, 9))
            b = a+rng.integers(0, 5, size=a.shape)
            for x, y, z in zip(a, b, broadcast_masks(a, b).tolist()):
                self.assertEqual(set(overlaps(x, y, range(9))), set(_maximal(z)))
            c = [1, 2, 1, 2, 3]
            r = plan(a, b, c, depth=4)
            self.assertEqual(r['cost'], solve(a, b, c, depth=4)['cost'])

    def test_closed_and_limited(self):
        self.assertIsNone(plan([[0, 1]], [[1, 2]], [1], depth=1)['cost'])
        self.assertEqual(plan([[0]], [[0]], [1])['cost'], 0)
        with self.assertRaises(ValueError):
            plan([[0]], [[0]], [1], budget=0)

    def test_routing(self):
        from dataclasses import replace
        from axiom_gtc.planning_routes import calibrate, dispatch
        x = [[0, 0, 1, 1], [1, 0, 1, 0]]
        options = dict(depth=2, budget=100)
        route = calibrate(x, x, [1, 1], repeats=5, **options)
        fast = replace(route, indexed=True)
        a, mode = dispatch(x, x, [1, 1], route=fast, **options)
        self.assertEqual(mode, 'indexed')
        b, mode = dispatch(x, x, [1, 2], route=fast, **options)
        self.assertEqual(mode, 'reference')
        self.assertEqual(a['cost'], 2)
        self.assertEqual(b['cost'], 3)
