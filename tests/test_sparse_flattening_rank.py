"""Exact sparse cut rank regressions against the dense reference."""
from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase

from axiom_gtc.finite_certificates import flattening_rank
from axiom_gtc.sparse_certificates import (
    discover_coordinate_subrank,
    discover_matrix_subrank,
    sparse_flattening_rank,
    verify_sparse_restriction,
)


class SparseFlatteningRankTests(TestCase):
    def compare_dense(self, shape, values, cuts, prime):
        entries = [(ix, v) for ix, v in
                   zip(product(*(range(n) for n in shape)), values) if v]
        for cut in cuts:
            with self.subTest(prime=prime, values=values, cut=cut):
                self.assertEqual(
                    sparse_flattening_rank(shape, entries, cut, prime=prime),
                    flattening_rank(shape, values, cut, prime=prime),
                )

    def test_exhaustive_binary_cube(self):
        for prime in (None, 2, 3):
            for values in product(range(2), repeat=8):
                self.compare_dense((2, 2, 2), values, ((0,), (1,), (2,)), prime)

    def test_seeded_rectangular_multileg(self):
        rng = Random(82937)
        for prime in (None, 2, 7):
            for _ in range(24):
                if prime is None:
                    values = [Fraction(rng.randrange(-3, 4), rng.randrange(1, 4))
                              for _ in range(24)]
                else:
                    values = [rng.randrange(prime) for _ in range(24)]
                self.compare_dense((2, 3, 2, 2), values,
                                   ((0,), (1, 3), (3, 1), (2, 0)), prime)

    def test_huge_shape_and_empty_support(self):
        shape = (10**9,) * 6
        entries = [((i,) * 6, 1) for i in range(4096)]
        self.assertEqual(sparse_flattening_rank(shape, entries, (1, 4, 5)), 4096)
        self.assertEqual(sparse_flattening_rank(shape, [], (1,)), 0)

    def test_late_row_has_earlier_pivot(self):
        entries = [((0, 1), 1), ((1, 0), 1), ((1, 1), 1), ((2, 0), 1)]
        self.assertEqual(sparse_flattening_rank((3, 2), entries, (0,), prime=2), 2)

    def test_work_and_storage_fail_closed(self):
        vandermonde = [((i-1, j), pow(i, j, 257))
                       for i in range(1, 49) for j in range(64)]
        with self.assertRaisesRegex(ValueError, 'work exceeded'):
            sparse_flattening_rank((48, 64), vandermonde, (0,), prime=257)
        fill_in = [((0, j), 1) for j in range(3)] + [((1, 0), 1)]
        fill_in += [((i, i), 1) for i in range(3, 4095)]
        with self.assertRaisesRegex(ValueError, 'storage exceeded'):
            sparse_flattening_rank((4096, 4096), fill_in, (0,), prime=2)

    def test_coefficient_growth_fails_closed(self):
        big = 1 << 250
        entries = [((0, 0), 1), ((0, 1), big), ((1, 0), big)]
        with self.assertRaisesRegex(ValueError, 'coefficient bound'):
            sparse_flattening_rank((2, 2), entries, (0,))

    def test_invalid_cut_and_input(self):
        for cut in (None, (), [], (0, 1), (-1,), (2,), (True,), (0, 0)):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                sparse_flattening_rank((2, 2), [], cut)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            sparse_flattening_rank((2, 2), [((0, 0), 1)] * 2, (0,))
        with self.assertRaisesRegex(ValueError, 'prime field'):
            sparse_flattening_rank((2, 2), [], (0,), prime=4)


class MatrixSubrankTests(TestCase):
    def assert_replays(self, shape, entries, dimension, result, prime=None):
        self.assertEqual(result['status'], 'found')
        self.assertTrue(
            verify_sparse_restriction(shape, entries, (dimension, dimension),
                                      [((i, i), 1) for i in range(dimension)],
                                      result['maps'], prime=prime)
        )

    def test_non_coordinate_rational_witness(self):
        shape = (2, 2)
        entries = [((0, 0), 1), ((0, 1), 1), ((1, 0), 1), ((1, 1), 2)]
        self.assertEqual(discover_coordinate_subrank(shape, entries, 2)['status'],
                         'no_coordinate_witness')
        result = discover_matrix_subrank(shape, entries, 2)
        self.assert_replays(shape, entries, 2, result)
        self.assertEqual(result, discover_matrix_subrank(shape, entries, 2))
        self.assertEqual(len(result['maps'][0]), 4)

    def test_exhaustive_2_by_3(self):
        shape = (2, 3)
        coords = list(product(range(2), range(3)))
        for prime in (None, 2, 3):
            for values in product(range(2), repeat=6):
                entries = [(ix, v) for ix, v in zip(coords, values) if v]
                rank = flattening_rank(shape, values, (0,), prime=prime)
                for d in (1, 2):
                    result = discover_matrix_subrank(shape, entries, d, prime=prime)
                    if rank >= d:
                        self.assert_replays(shape, entries, d, result, prime)
                    else:
                        self.assertEqual(result, {'status': 'insufficient_rank', 'rank': rank})

    def test_seeded_4_by_5(self):
        rng = Random(91751)
        shape = (4, 5)
        coords = list(product(range(4), range(5)))
        for prime in (None, 2, 7):
            for _ in range(50):
                if prime is None:
                    values = [Fraction(rng.randrange(-2, 3), rng.randrange(1, 4))
                              for _ in coords]
                else:
                    values = [rng.randrange(prime) for _ in coords]
                entries = [(ix, v) for ix, v in zip(coords, values) if v]
                rank = flattening_rank(shape, values, (0,), prime=prime)
                for d in range(1, 5):
                    result = discover_matrix_subrank(shape, entries, d, prime=prime)
                    if rank >= d:
                        self.assert_replays(shape, entries, d, result, prime)
                    else:
                        self.assertEqual(result, {'status': 'insufficient_rank', 'rank': rank})

    def test_huge_shape_with_nonmonotone_pivots(self):
        shape = (10**9, 10**9)
        entries = [((0, 10**9 - 1), 1), ((10**9 - 1, 0), 2),
                   ((10**9 - 1, 10**9 - 1), 1)]
        for prime in (None, 3):
            self.assert_replays(shape, entries, 2,
                                discover_matrix_subrank(shape, entries, 2, prime=prime), prime)

    def test_invalid_dimension_field_and_certificate_storage(self):
        for shape, dimension in [((2, 2, 2), 2), ((2, 2), 3), ((2, 2), True),
                                 ((20, 20), 17)]:
            with self.assertRaisesRegex(ValueError, 'diagonal dimension'):
                discover_matrix_subrank(shape, [], dimension)
        with self.assertRaisesRegex(ValueError, 'prime field'):
            discover_matrix_subrank((2, 2), [], 1, prime=4)
        entries = [((i, i), 1) for i in range(4096)]
        with self.assertRaisesRegex(ValueError, 'aggregate input entry budget'):
            discover_matrix_subrank((4096, 4096), entries, 1, prime=2)
