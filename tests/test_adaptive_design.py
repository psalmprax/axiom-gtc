import os
import random
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from axiom_gtc.adaptive_design import maximal_groups, next_action, solve_two


def oracle(t, r):
    # All endpoints and midpoints, in doubled integer units. No sorting
    # or score kernel is needed to test a proposed second observation.
    def works(i):
        endpoints = sorted({x+d for x in t[i] for d in (-r[i], r[i])})
        probes = [2*x for x in endpoints]+[a+b for a,b in zip(endpoints, endpoints[1:])]
        for z in probes:
            live = [k for k, x in enumerate(t[i]) if abs(2*x-z) <= 2*r[i]]
            if len(live) <= 1:
                continue
            if not any(all(abs(row[a]-row[b]) > 2*r[j] for a in live for b in live if a < b)
                       for j, row in enumerate(t) if i != j):
                return False
        return True
    return [i for i in range(len(t)) if works(i)]


@unittest.skipIf(np is None, "optional numpy")
class DecisionTests(unittest.TestCase):
    def test_strict_advantage(self):
        rows = [[0, 0, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0]]
        out = solve_two(rows, [0, 0, 0])
        self.assertEqual(out["valid_first"], [0])
        self.assertEqual(next_action(out, [0, 1]), 1)
        self.assertEqual(next_action(out, [2, 3]), 2)
        self.assertIsNone(next_action(out, [1]))
        for bad in ([], [0, 3]):
            with self.assertRaises(ValueError):
                next_action(out, bad)

    def test_endpoints(self):
        self.assertEqual(list(maximal_groups([4, 0, 2], 1)), [(1, 2), (0, 2)])
        self.assertIsNone(solve_two([[2, 2], [4, 6]], [0, 1])["first"])
        self.assertEqual(solve_two([[-2**31, 2**31-1]], [2**31-1])["first"], 0)
        for t, r in (([[2]], [1]), ([[2, 3]], [-1]), ([[1, 2]], [])):
            with self.assertRaises(ValueError):
                solve_two(t, r)

    def test_against_continuous_oracle(self):
        rng = random.Random(2312)
        for _ in range(150):
            m, n = rng.randint(1, 9), rng.randint(2, 12)
            rows = [[rng.randrange(-7, 8) for _ in range(n)] for _ in range(m)]
            r = [rng.randrange(4) for _ in range(m)]
            out = solve_two(rows, r, plan="batched")
            self.assertEqual(out["valid_first"], oracle(rows, r))
            self.assertEqual(len(out["blocked"])+len(out["valid_first"]), m)

    @unittest.skipUnless(os.environ.get("GTC_TEST_CUDA") == "1", "requires CuPy and GPU")
    def test_device_policy(self):
        rows = [[0, 0, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0]]
        self.assertEqual(solve_two(rows, [0]*3, plan="cuda-128"), solve_two(rows, [0]*3))


if __name__ == "__main__":
    unittest.main()
