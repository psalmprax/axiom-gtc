"""Exact sparse cut rank regressions against the dense reference."""
from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase

from axiom_gtc.finite_certificates import flattening_rank
from axiom_gtc.sparse_certificates import sparse_flattening_rank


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
