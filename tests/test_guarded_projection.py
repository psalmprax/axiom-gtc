from dataclasses import replace
import unittest
import numpy as np
from axiom_gtc.guarded_projection import GuardedProjection, Evidence, quality


class Policy(unittest.TestCase):
    def test_quality_and_repair(self):
        rng = np.random.default_rng(1284)
        w = rng.normal(size=(64, 32)).astype('f')
        w[:40] = 1
        w[:40, 0] = np.arange(40) % 2
        g = GuardedProjection(w)
        x = rng.normal(size=(48, 32)).astype('f')
        x[0] = 0
        out, count = g.candidate(x)
        self.assertTrue(0 < count < out.size)
        np.testing.assert_allclose(out, x@w.T, atol=.00251)
        a, delta = quality(x@w.T, out, [1]*len(x))
        self.assertEqual(a, 1.)
        self.assertLessEqual(delta, .005)
        with self.assertRaises(ValueError):
            quality(out, out, [-1]*len(x))

    def test_router(self):
        g = GuardedProjection(np.eye(3))
        x = np.eye(3, dtype='f')
        a = Evidence(g.workload(x), 'A', (2.,)*15, (1.,)*15, .99, .001, 50)
        b = replace(a, corpus='B')
        def route(r):
            return g.apply(x, [a, r], memory_limit=64)[1]
        self.assertEqual(route(b), 'guarded')
        for bad in (a, replace(b, agreement=.9792), replace(b, nll_delta=.006),
                    replace(b, peak_bytes=100), replace(b, candidate_ms=(1.,)*13+(5.,)*2),
                    replace(b, agreement=np.nan), replace(b, workload=('other',))):
            self.assertEqual(route(bad), 'dense')
