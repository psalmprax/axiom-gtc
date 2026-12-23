"""Parity of the ranked pair index, native vector masks and original planner."""
import importlib.util
from pathlib import Path
import shutil
import sys
import unittest
import numpy as np
from axiom_gtc.interval_policy import bounds, broadcast_masks, solve, replay


class IndexTests(unittest.TestCase):
    def test_random_cost_and_budget(self):
        rng = np.random.default_rng(74618)
        for i in range(1000):
            m, n = int(rng.integers(1, 13)), int(rng.integers(1, 10))
            lo = rng.integers(-6, 8, size=(m, n))
            hi = lo + rng.integers(0, 7, size=(m, n))
            c = rng.integers(1, 6, size=m).tolist()
            depth = i % 5
            expect = solve(lo, hi, c, depth=depth)
            found = solve(lo, hi, c, depth=depth, indexed=True)
            self.assertEqual(expect, found, i)
            if expect['status'] == 'solved':
                self.assertEqual(expect['cost'], replay(lo, hi, c, expect['policy'], depth=depth)['cost'])
            if expect['visits'] > 1:
                for budget in (expect['visits']-1, expect['visits']):
                    self.assertEqual(solve(lo, hi, c, depth=depth, budget=budget),
                                     solve(lo, hi, c, depth=depth, indexed=True, budget=budget), i)

    def test_byte_boundaries_and_last_rank(self):
        for m in (1, 7, 8, 9, 63, 64, 65, 129, 4096):
            row = np.zeros((m, 64), dtype=np.int32)
            row[0] = np.arange(64)
            prices = [2]+[1]*(m-1)
            got = solve(row, row, prices, depth=1, budget=m, indexed=True)
            self.assertEqual(got['policy']['action'], 0)
            self.assertEqual(got['visits'], m)
            if m > 1:
                self.assertEqual(solve(row, row, prices, depth=1, budget=m-1,
                                       indexed=True)['status'], 'unresolved')

    def test_reject_bad_mask_backends(self):
        for output in (None, np.zeros((1, 1)), np.zeros((1, 5), dtype=np.uint64)):
            with self.assertRaises(ValueError):
                solve([[0]], [[0]], [1], backend=lambda a, b: output)
        with self.assertRaises(ValueError):
            solve([[0]], [[0]], [1], indexed=1)

    @unittest.skipUnless(shutil.which('cc') and sys.platform == 'linux', 'requires Linux C compiler')
    def test_cpu_all_widths(self):
        spec = importlib.util.spec_from_file_location('interval_native',
               Path(__file__).resolve().parents[1]/'benchmarks/interval_native.py')
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        with native.engine() as backends:
            for n in range(1, 65):
                lo, hi = native.case(2577+n, 17, n)
                want = broadcast_masks(lo, hi)
                for fn in [*backends.values(), native.packed]:
                    np.testing.assert_array_equal(want, fn(lo, hi))
            lo, hi = bounds([[-2**31, 0, 1], [1, 2, 2]], [[0, 1, 2**31-1], [1, 2, 2]])
            for fn in backends.values():
                self.assertEqual(solve(lo, hi, [1, 2]), solve(lo, hi, [1, 2], indexed=True, backend=fn))
