"""Sparse shared-index products and two-error witness replay."""
import json
from fractions import Fraction
from itertools import combinations, permutations, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from axiom_gtc.finite_certificates import shared_index_tensor, two_error_cut_bound
from axiom_gtc.sparse_certificates import (
    sparse_shared_index_tensor,
    sparse_two_error_cut_bound,
    verify_sparse_two_error,
    verify_sparse_json,
)


def _sparsify(shape, values):
    return tuple((ix, v) for ix, v in zip(
        product(*(range(d) for d in shape)), values) if v)


class SparseSharedIndexTests(TestCase):
    def test_seeded_consistency_with_dense_implementation(self):
        random = Random(7279)
        for _ in range(120):
            legs = random.randrange(2, 5)
            factors = tuple(
                (tuple(sorted(random.sample(range(legs), random.randrange(1, legs+1)))), 2)
                for _ in range(random.randrange(3))
            )
            shape, y = shared_index_tensor(legs, factors)
            self.assertEqual(sparse_shared_index_tensor(legs, factors),
                             (shape, _sparsify(shape, y)))
            # Use positive dyadic exponents, a valid relative residual, and
            # an integer structured error, with the exact identity intact.
            at = next(i for i, v in enumerate(y) if v)
            g, e, z = [0]*len(y), [0]*len(y), list(y)
            g[at], e[at] = 8, Fraction(1, 2)
            z[at] -= g[at] + e[at]
            cut = tuple(sorted(random.sample(range(legs), random.randrange(1, legs))))
            controls = dict(b=1, q=3, epsilon=Fraction(1, 2))
            sp = lambda vs: _sparsify(shape, vs)
            with self.subTest(factors=factors, cut=cut):
                self.assertEqual(two_error_cut_bound(legs, factors, z, g, e, cut, **controls),
                                 sparse_two_error_cut_bound(
                                     legs, factors, sp(z), sp(g), sp(e), cut, **controls))
                self.assertIsNone(sparse_two_error_cut_bound(
                    legs, factors, sp(z), sp(g), sp(e), cut, **dict(controls, q=4)))

    def test_hypersparse_repeated_crossing_factors(self):
        factors = (((0, 1, 2, 3, 4, 5), 16),) * 2
        shape, y = sparse_shared_index_tensor(6, factors)
        self.assertEqual(shape, (256,) * 6)
        self.assertEqual(y, tuple(((i,) * 6, 1) for i in range(256)))
        result = sparse_two_error_cut_bound(6, factors, y, (), (), (0, 2, 4),
                                            b=0, q=3, epsilon=0)
        self.assertEqual(result, {'source_rank': 256, 'rank_lower': 256,
                                  'observed_rank': 256, 'log_upper': 0})

    def test_support_touches_implicit_zero_coordinates(self):
        shape = (2, 2)
        y = (((0, 0), 1),)
        z = (((0, 0), 1), ((1, 0), 8), ((1, 1), Fraction(1, 2)))
        g = (((1, 0), -8),)
        e = (((1, 1), Fraction(-1, 2)),)
        self.assertTrue(verify_sparse_two_error(
            shape, y, z, g, e, b=1, q=3, epsilon=Fraction(1, 2)))
        for kwargs in (dict(b=0, q=3, epsilon=Fraction(1, 2)),
                       dict(b=1, q=4, epsilon=Fraction(1, 2)),
                       dict(b=1, q=3, epsilon=Fraction(49, 100))):
            self.assertFalse(verify_sparse_two_error(shape, y, z, g, e, **kwargs))
        self.assertFalse(verify_sparse_two_error(
            shape, y, z, g, (), b=1, q=3, epsilon=Fraction(1, 2)))

    def test_mixed_radix_with_factor_order_and_disconnected_leg(self):
        factors = (((1, 2), 3), ((0, 2), 2), ((0, 2), 2), ((2,), 1))
        shape, entries = sparse_shared_index_tensor(4, factors)
        expected = tuple(sorted(((2*b+c, a, 4*a+2*b+c, 0), 1)
                                for a, b, c in product(range(3), range(2), range(2))))
        self.assertEqual(shape, (4, 3, 12, 1))
        self.assertEqual(entries, expected)
        result = sparse_two_error_cut_bound(4, factors, entries, (), (), (0,),
                                            b=0, q=1, epsilon=0)
        self.assertEqual(result['source_rank'], 4)

    def test_invalid_inputs_and_resource_limits_fail_closed(self):
        factors = (((0, 1), 16),) * 4
        with self.assertRaisesRegex(ValueError, 'support budget'):
            sparse_shared_index_tensor(2, factors)
        with self.assertRaisesRegex(ValueError, 'construction work'):
            sparse_shared_index_tensor(6, (((0, 1, 2, 3, 4, 5), 16),)*3)
        for invalid in [(((0, 0), 2),), (((1, 0), 2),), (((), 2),),
                        (((0, 1), True),), (((0, 6), 2),)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                sparse_shared_index_tensor(6, invalid)
        entries = (((0, 0), 1),)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            verify_sparse_two_error((2, 2), entries*2, entries, (), (),
                                    b=0, q=1, epsilon=0)
        with self.assertRaisesRegex(ValueError, 'aggregate two-error'):
            verify_sparse_two_error((2, 2), entries*4096, entries, (), (),
                                    b=0, q=1, epsilon=0)
        with self.assertRaisesRegex(ValueError, 'coefficient bound'):
            # Exact identity but independent norm evaluation exceeds bounds.
            verify_sparse_two_error((1, 1), (((0, 0), 1 << 250),),
                                    (((0, 0), 1 << 250),), (), (),
                                    b=0, q=1, epsilon=0)
        with self.assertRaisesRegex(ValueError, 'invalid bipartition'):
            sparse_two_error_cut_bound(2, (), entries, (), (), (), b=0, q=1, epsilon=0)

    def test_external_cut_bound_certificate(self):
        def wire(**updates):
            certificate = dict(
                version=1, kind='sparse_shared_index_cut_bound', prime=None,
                legs=2, factors=[[[0, 1], 2]], cut=[0], b=1, q=3,
                epsilon=[1, 2], z=[[[0, 0], [-15, 2]], [[1, 1], 1]],
                g=[[[0, 0], 8]], e=[[[0, 0], [1, 2]]],
            )
            return json.dumps(dict(certificate, **updates)).encode('ascii')

        expected = sparse_two_error_cut_bound(
            2, (((0, 1), 2),), (((0, 0), Fraction(-15, 2)), ((1, 1), 1)),
            (((0, 0), 8),), (((0, 0), Fraction(1, 2)),), (0,),
            b=1, q=3, epsilon=Fraction(1, 2),
        )
        self.assertIsNotNone(expected)
        self.assertEqual(verify_sparse_json(wire()), expected)
        self.assertIsNone(verify_sparse_json(wire(q=4)))
        for updates in (
            dict(prime=31), dict(version=True), dict(rank_lower=2),
            dict(legs=True), dict(cut=[True]), dict(cut=[0, 0]),
            dict(factors=[[[0, 0], 2]]), dict(factors=[[[0, 1], True]]),
            dict(epsilon=[2, 4]), dict(epsilon=0.5), dict(epsilon=[1, -2]),
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                verify_sparse_json(wire(**updates))
        with self.assertRaises(ValueError):
            verify_sparse_json(wire().replace(b'"version": 1', b'"version": 1, "version": 1'))

    def test_exact_minor_oracle_with_nonzero_residuals(self):
        # Two crossing binary factors give I_4. Discover observed rank
        # through all minors, independently of sparse or dense elimination.
        def rank_by_minors(matrix):
            for size in range(4, 0, -1):
                indices = tuple(combinations(range(4), size))
                terms = tuple((perm, (-1) ** sum(
                    perm[i] > perm[j]
                    for i in range(size) for j in range(i+1, size)))
                    for perm in permutations(range(size)))
                for rows, cols in product(indices, repeat=2):
                    if sum(sign * product_of(matrix[rows[i]][cols[perm[i]]]
                                             for i in range(size))
                           for perm, sign in terms):
                        return size
            return 0

        def product_of(values):
            value = 1
            for factor in values:
                value *= factor
            return value

        random = Random(20261215)
        factors = (((0, 1), 2),) * 2
        support = tuple(product(range(4), repeat=2))
        for trial in range(80):
            if trial % 4 == 0:
                position = trial // 4 % 4
                residual = {(position, position): Fraction(1)}
                expected_rank = 3
            else:
                residual = {
                    ix: Fraction(random.choice((-1, 1)), 2)
                    for ix in random.sample(support, random.randrange(1, 5))
                }
                expected_rank = None
            matrix = [[int(i == j) - residual.get((i, j), 0)
                       for j in range(4)] for i in range(4)]
            z = tuple(((i, j), matrix[i][j]) for i, j in support if matrix[i][j])
            e = tuple(sorted(residual.items()))
            observed = rank_by_minors(matrix)
            if expected_rank is not None:
                self.assertEqual(observed, expected_rank)
            self.assertLessEqual(sum(value * value for value in residual.values()), 1)
            for cut in ((0,), (1,)):
                replay = sparse_two_error_cut_bound(2, factors, z, (), e, cut,
                                                    b=1, q=3, epsilon=Fraction(1, 2))
                self.assertEqual(replay['source_rank'], 4)
                self.assertEqual(replay['observed_rank'], observed)
                self.assertLessEqual(replay['rank_lower'], observed)

    def test_combined_admission_precedes_source_and_rank(self):
        factors = (((0, 1), 2),)
        prefix = 'axiom_gtc.sparse_certificates.'
        with patch(prefix + 'MAX_STORED', 3), \
                patch(prefix + '_shared_index_entries') as build, \
                patch(prefix + 'sparse_flattening_rank') as rank:
            with self.assertRaisesRegex(ValueError, 'aggregate two-error'):
                sparse_two_error_cut_bound(2, factors, [None, None], (), (),
                                            (0,), b=0, q=1, epsilon=0)
            build.assert_not_called()
            rank.assert_not_called()
        z = (((0, 0), 1), ((1, 1), 1))
        with patch(prefix + 'MAX_STORED', 4):
            self.assertEqual(sparse_two_error_cut_bound(
                2, factors, z, (), (), (0,), b=0, q=1, epsilon=0
            )['observed_rank'], 2)

    def test_bad_metadata_and_witness_precede_rank(self):
        factors = (((0, 1), 2),)
        prefix = 'axiom_gtc.sparse_certificates.'
        with patch(prefix + '_shared_index_entries') as build, \
                patch(prefix + 'sparse_flattening_rank') as rank:
            for cut, b, q, epsilon in (((), 0, 1, 0), ((0,), -1, 1, 0),
                                       ((0,), 0, 0, 0), ((0,), 0, 1, 1)):
                with self.assertRaises(ValueError):
                    sparse_two_error_cut_bound(2, factors, (), (), (), cut,
                                                b=b, q=q, epsilon=epsilon)
            build.assert_not_called()
            rank.assert_not_called()
        with patch(prefix + 'sparse_flattening_rank') as rank:
            self.assertIsNone(sparse_two_error_cut_bound(
                2, factors, (), (), (), (0,), b=0, q=1, epsilon=0
            ))
            rank.assert_not_called()
