"""Order-three mixed-map witness controls and a small orbit oracle."""
from fractions import Fraction
from itertools import product
from math import isqrt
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
        self.assertGreater(result['empty_slice_pairs'], 0)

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
        for prime in (4, 37, True):
            with self.subTest(prime=prime), self.assertRaises(ValueError):
                discover_order3_subrank2((2, 2, 2), TARGET, prime=prime)
        for shape in ((2, 2), (1, 2, 2), (2, 2, 2, 2)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                discover_order3_subrank2(shape, TARGET, prime=2)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            discover_order3_subrank2((2, 2, 2), (TARGET[0],)*2, prime=2)


class RationalOrderThreeSubrankTests(TestCase):
    def assert_replay(self, entries, result):
        self.assertEqual(result['status'], 'found')
        self.assertTrue(verify_sparse_restriction(
            (2, 2, 2), entries, (2, 2, 2), TARGET, result['maps']))

    def test_exact_discriminant_oracle_on_ternary_coefficients(self):
        # A regular binary quadratic splits into two distinct rational
        # projective roots iff its discriminant is a nonzero square. This
        # includes a simple root at infinity when the leading term is zero.
        # With two distinct roots, the nonzero singular slices are rank one.
        # Their factors must be independent on both sides: otherwise every
        # combination would be singular, contrary to regularity.
        for values in product((-1, 0, 1), repeat=8):
            a, b, c, d, e, f, g, h = values
            # Lexicographic tensor layout varies the slice axis fastest.
            det_at_0 = a*g - c*e
            det_at_1 = (a+b)*(g+h) - (c+d)*(e+f)
            det_at_inf = b*h - d*f
            linear = det_at_1 - det_at_0 - det_at_inf
            disc = linear**2 - 4*det_at_0*det_at_inf
            split = disc > 0 and isqrt(disc)**2 == disc
            entries = tuple((ix, v) for ix, v in zip(COORDS, values) if v)
            result = discover_order3_subrank2((2, 2, 2), entries)
            if split:
                self.assert_replay(entries, result)
            else:
                self.assertEqual(result['status'], 'no_block_witness')
                self.assertNotIn('rank', result)

    def test_known_fractional_change_of_basis_and_determinism(self):
        # Build two rank-one terms directly with invertible factor pairs,
        # an oracle different from finding quadratic roots.
        u1, u2 = (Fraction(2, 3), 1), (1, Fraction(3, 5))
        v1, v2 = (1, Fraction(-3, 7)), (Fraction(5, 2), 1)
        w1, w2 = (Fraction(1, 5), Fraction(-1, 3)), (1, Fraction(7, 11))
        entries = tuple((ix, v) for ix in COORDS
                        if (v := u1[ix[0]]*v1[ix[1]]*w1[ix[2]]
                            + u2[ix[0]]*v2[ix[1]]*w2[ix[2]]))
        result = discover_order3_subrank2((2, 2, 2), entries)
        self.assert_replay(entries, result)
        self.assertEqual(result, discover_order3_subrank2((2, 2, 2), entries, prime=None))
        self.assertEqual(discover_coordinate_subrank(
            (2, 2, 2), entries, 2)['status'], 'no_coordinate_witness')

    def test_no_rational_root_repeated_root_and_infinity(self):
        # Identity and the 90-degree rotation give det(I+tR)=1+t².
        nonsplit = (((0, 0, 0), 1), ((0, 1, 1), -1),
                    ((1, 0, 1), 1), ((1, 1, 0), 1))
        w = (((0, 0, 1), 1), ((0, 1, 0), 1), ((1, 0, 0), 1))
        for entries in (nonsplit, w):
            self.assertEqual(discover_order3_subrank2(
                (2, 2, 2), entries)['status'], 'no_block_witness')
        self.assert_replay(TARGET, discover_order3_subrank2((2, 2, 2), TARGET))

    def test_rational_budget_and_coefficient_growth_fail_closed(self):
        complete = discover_order3_subrank2((2, 2, 2), TARGET)
        partial = discover_order3_subrank2(
            (2, 2, 2), TARGET, work_budget=complete['work'] - 1)
        self.assertEqual(partial['status'], 'exhausted')
        self.assertNotIn('maps', partial)
        self.assertEqual(complete, discover_order3_subrank2(
            (2, 2, 2), TARGET, work_budget=complete['work']))
        big = 1 << 250
        entries = (((0, 0, 0), big), ((0, 1, 1), 1), ((1, 1, 0), big))
        with self.assertRaisesRegex(ValueError, 'coefficient bound'):
            discover_order3_subrank2((2, 2, 2), entries)


class OrderThreeSparsePrefilterTests(TestCase):
    def test_many_irrelevant_slices_do_not_consume_candidate_budget(self):
        hi = 10**9 - 1
        shape = (10**9,) * 3
        entries = (((0, 0, 64), 1), ((1, 1, 65), 1)) + tuple(
            ((hi, hi, k), 1) for k in range(64))
        for prime in (None, 2, 31):
            result = discover_order3_subrank2(
                shape, entries, prime=prime, candidate_budget=1)
            self.assertEqual(result['status'], 'found')
            self.assertEqual(result['examined'], 1)
            self.assertEqual(result['row_column_pairs'], 1)
            self.assertEqual(result['empty_slice_pairs'], 2144)
            self.assertTrue(verify_sparse_restriction(
                shape, entries, (2, 2, 2), TARGET, result['maps'], prime=prime))

    def test_occupied_slices_with_missing_row_or_column_are_rejected(self):
        entries = (((0, 0, 0), 1), ((0, 0, 1), 1), ((1, 1, 2), 1))
        stopped = discover_order3_subrank2((2, 2, 3), entries, prime=31,
                                          candidate_budget=1)
        self.assertEqual(stopped['status'], 'exhausted')
        self.assertEqual(stopped['support_rejected'], 1)
        self.assertNotIn('maps', stopped)
        result = discover_order3_subrank2((2, 2, 3), entries, prime=31)
        self.assertEqual(result['status'], 'found')
        self.assertTrue(verify_sparse_restriction(
            (2, 2, 3), entries, (2, 2, 2), TARGET, result['maps'], prime=31))

    def test_visited_empty_cell_pair_work_is_charged(self):
        entries = (((0, 0, 0), 1), ((1, 1, 1), 1), ((5, 5, 2), 1))
        for budget in (31, 32, 40, 50):
            result = discover_order3_subrank2((6, 6, 3), entries,
                                              prime=2, work_budget=budget)
            self.assertEqual(result['status'], 'exhausted')
            self.assertLessEqual(result['work'], budget)
            self.assertNotIn('maps', result)
