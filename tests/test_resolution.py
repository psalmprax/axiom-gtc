import unittest
import numpy as np
from axiom_gtc.resolution import plan, infer, replay


class Ranges(unittest.TestCase):
    def test_irregular_interval_sensors(self):
        for seed in range(5):
            g = np.random.default_rng(seed)
            centers = g.normal(size=(109, 3))
            probes = g.normal(size=(14, 3))
            m = np.rint(8*probes@centers.T).astype(int)
            radius = g.integers(1, 4, size=m.shape)
            lo, hi = m-radius, m+radius
            x = np.rint(centers[:, 2]*100).astype(int)
            targets = np.c_[x-1, x+2]
            prices = g.integers(1, 6, len(lo)).tolist()
            r = plan(lo, hi, prices, targets, depth=6)
            self.assertEqual(r['status'], 'feasible')
            self.assertEqual(r['floor']['diameter'], r['checked']['diameter'])
            for i in range(len(x)):
                a, b = infer(lo, hi, prices, targets, r, lambda j: int(lo[j,i]), depth=6)['interval']
                self.assertLessEqual(a, x[i])
                self.assertGreaterEqual(b, x[i])

    def test_closed_and_infeasible(self):
        args = ([[0, 1]], [[1, 4]], [2], [[-1, 0], [1, 3]])
        r = plan(*args, tolerance=3)
        self.assertEqual(r['status'], 'impossible_in_box_model')
        self.assertEqual(r['floor'], dict(diameter=4, pair=[1, 0], readings=[1]))
        self.assertEqual(plan(*args)['checked']['cost'], 0)

    def test_reject(self):
        a = [[0, 1, 1], [1, 1, 0]]
        args = (a, a, [2, 1], [[0,0],[1,1],[2,2]])
        self.assertEqual(plan(*args, budget=1)['status'], 'unresolved')
        r = plan(*args)
        with self.assertRaises(ValueError):
            infer(*args, r, lambda j: 22, depth=2)
        r['policy']['branches'].clear()
        with self.assertRaises(ValueError):
            replay(*args, r['policy'], depth=2, tolerance=0)
