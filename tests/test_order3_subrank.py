"""Order-three mixed-map witness controls and a small orbit oracle."""
from itertools import product
from unittest import TestCase

from axiom_gtc.sparse_certificates import (
    discover_coordinate_subrank,
    discover_order3_subrank2,
    verify_sparse_restriction,
)

COORDS = tuple(product(range(2), repeat=3))
TARGET = (((0, 0, 0), 1), ((1, 1, 1), 1))


def _binary_diagonal_orbit():
    # GL(2,2) consists of all ordered pairs of distinct nonzero columns.
    # An inverse exists on each leg iff its columns form such a pair.
    pairs = [(u, v) for u, v in product(((0, 1), (1, 0), (1, 1)), repeat=2)
             if u != v]
    return {
        tuple((u[i]*x[j]*s[k]) ^ (v[i]*y[j]*t[k]) for i, j, k in COORDS)
        for (u, v), (x, y), (s, t) in product(pairs, repeat=3)
    }


class OrderThreeSubrankTests(TestCase):
    def assert_replay(self, shape, entries, result, prime):
        self.assertEqual(result['status'], 'found')
        self.assertTrue(verify_sparse_restriction(
            shape, entries, (2, 2, 2), TARGET, result['maps'], prime=prime))

    def test_exhaustive_binary_cube_against_inverse_orbit(self):
        positive = _binary_diagonal_orbit()
        self.assertEqual(len(positive), 108)
        for values in product(range(2), repeat=8):
            entries = tuple((ix, v) for ix, v in zip(COORDS, values) if v)
            with self.subTest(values=values):
                result = discover_order3_subrank2((2, 2, 2), entries, prime=2)
                if values in positive:
                    self.assert_replay((2, 2, 2), entries, result, 2)
                else:
                    self.assertEqual(result['status'], 'no_block_witness')
                    self.assertNotIn('maps', result)

    def test_mixed_maps_over_prime_fields(self):
        # T = e0^3 + (e0+e1)^3. Every leg requires coordinate mixing
        # for this decomposition. Scaling by 2 is nonzero for both primes.
        entries = tuple((ix, (2 + int(ix == (0, 0, 0))))
                        for ix in COORDS)
        for prime in (5, 31):
            self.assertEqual(discover_coordinate_subrank(
                (2, 2, 2), entries, 2, prime=prime)['status'], 'no_coordinate_witness')
            result = discover_order3_subrank2((2, 2, 2), entries, prime=prime)
            self.assert_replay((2, 2, 2), entries, result, prime)
            self.assertEqual(result, discover_order3_subrank2(
                (2, 2, 2), entries, prime=prime))

    def test_huge_sparse_block_and_outside_entries(self):
        hi = 10**9 - 1
        shape = (10**9,) * 3
        entries = tuple(sorted(
            [(tuple(hi*x for x in ix), 1 + int(ix == (0, 0, 0))) for ix in COORDS]
            + [((1, 1, hi), 1), ((0, hi, 1), 1)]))
        result = discover_order3_subrank2(shape, entries, prime=5)
        self.assert_replay(shape, entries, result, 5)
        self.assertGreater(result['examined'], 1)

    def test_w_obstruction_is_only_no_block_witness(self):
        w = (((0, 0, 1), 1), ((0, 1, 0), 1), ((1, 0, 0), 1))
        for prime in (2, 3, 5):
            result = discover_order3_subrank2((2, 2, 2), w, prime=prime)
            self.assertEqual(result['status'], 'no_block_witness')
            self.assertNotIn('rank', result)

    def test_structural_and_replay_work_budgets_fail_closed(self):
        complete = discover_order3_subrank2((2, 2, 2), TARGET, prime=2)
        self.assert_replay((2, 2, 2), TARGET, complete, 2)
        for budget in (0, 1, 18, 35, complete['work'] - 1):
            partial = discover_order3_subrank2(
                (2, 2, 2), TARGET, prime=2, work_budget=budget)
            self.assertEqual(partial['status'], 'exhausted')
            self.assertNotIn('maps', partial)
            self.assertLessEqual(partial['work'], budget)
        self.assertEqual(complete, discover_order3_subrank2(
            (2, 2, 2), TARGET, prime=2, work_budget=complete['work']))
        self.assertEqual(discover_order3_subrank2(
            (2, 2, 2), TARGET, prime=2, candidate_budget=0)['status'], 'exhausted')

    def test_invalid_inputs(self):
        for prime in (None, 4, 37, True):
            with self.subTest(prime=prime), self.assertRaises(ValueError):
                discover_order3_subrank2((2, 2, 2), TARGET, prime=prime)
        for shape in ((2, 2), (1, 2, 2), (2, 2, 2, 2)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                discover_order3_subrank2(shape, TARGET, prime=2)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            discover_order3_subrank2((2, 2, 2), (TARGET[0],)*2, prime=2)
