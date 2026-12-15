"""Sparse shared-index products and two-error witness replay."""
import json
from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase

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
