"""Reusable contraction tests against the one-off sparse reference."""
from fractions import Fraction
from itertools import product
from random import Random
import ctypes as C
import os
from struct import pack
import unittest

from axiom_gtc import NativeEngine

from axiom_gtc.coordinate_sparse_plan import (
    ProjectedContraction, prepare_coordinate_contraction, prepare_coordinate_selected_values,
)
from axiom_gtc.sparse import SparseTensor, contract_sparse


def replace(tensor, values):
    return SparseTensor(tensor.shape, ((coord, v) for (coord, _), v
                                      in zip(tensor.entries, values, strict=True) if v))


class CoordinateContractionTests(unittest.TestCase):
    def test_seeded_multiaxis_reference_and_queries(self):
        rng = Random(966019)
        for ashape, bshape, aa, ba in (
                ((2, 3, 4), (4, 5, 2), (2, 0), (0, 2)),
                ((2, 3), (2, 4), (0,), (0,)),
                ((2, 3), (4, 2), (), ()),
                ((2, 3), (3, 2), (0, 1), (1, 0)),
                ((), (), (), ())):
            a, b = [SparseTensor(shape, ((ix, 1) for ix in product(
                *(range(d) for d in shape)) if rng.randrange(3)))
                    for shape in (ashape, bshape)]
            full = prepare_coordinate_contraction(a, b, aa, ba)
            coords = tuple(ix for ix in product(*(range(d) for d in full.shape))
                           if rng.randrange(2))
            projected = prepare_coordinate_contraction(a, b, aa, ba, output_coordinates=coords)
            direct = prepare_coordinate_selected_values(a, b, aa, ba, output_coordinates=iter(coords))
            for _ in range(12):
                for rational in (False, True):
                    x, y = [tuple(Fraction(v, rng.randint(1, 8)) if rational else v
                                  for v in (rng.randint(-8, 8) for _ in t.entries))
                            for t in (a, b)]
                    reference = contract_sparse(replace(a, x), replace(b, y), aa, ba)
                    self.assertEqual(full.execute(x, y), reference)
                    expected = dict(reference.entries)
                    self.assertEqual(projected.execute(x, y), ProjectedContraction(
                        full.shape, coords, tuple(expected.get(ix, 0) for ix in coords)))
                    self.assertEqual(direct.execute(x, y), tuple(expected.get(ix, 0) for ix in coords))
                    self.assertEqual(projected.selected_values_plan().execute(x, y),
                                     tuple(expected.get(ix, 0) for ix in coords))

    def test_direct_scope_outputs_and_caps(self):
        a = SparseTensor((2, 1), [((0, 0), 1), ((1, 0), 1)])
        b = SparseTensor((1, 3), [((0, 0), 1), ((0, 1), 1)])
        def build(coords=((1, 0), (1, 2)), **kw):
            return prepare_coordinate_selected_values(a, b, (1,), (0,), output_coordinates=coords, **kw)
        view = build(max_terms=1, max_prepare_work=8, max_plan_bytes=16)
        self.assertEqual(view.packed_payload_bytes, 16)
        self.assertEqual(view.execute((object(), 7), (3, object())), (21, 0))
        self.assertEqual(build((), max_plan_bytes=0).execute((None, None), (None, None)), ())
        for args, error in (({'max_plan_bytes': 15}, 'packed byte'),
                            ({'max_terms': 0}, 'term budget'),
                            ({'max_prepare_work': 7}, 'preparation work')):
            with self.assertRaisesRegex(ValueError, error):
                build(**args)
        for coords in (((1, 0), (1, 0)), ((1, 2), (1, 0)), ((0, 3),), None):
            with self.assertRaises(ValueError):
                build(coords)
        for cap in ('max_plan_outputs', 'max_output_entries'):
            with self.assertRaises(ValueError):
                build(**{cap: 1})

    def test_direct_widen_admission_and_record_integrity(self):
        n = 65_537
        v = SparseTensor((n,), (((i,), 1) for i in range(n)))
        def build(cap):
            return prepare_coordinate_selected_values(v, v, (0,), (0,),
                        output_coordinates=((),), max_plan_bytes=cap)
        with self.assertRaisesRegex(ValueError, 'packed byte budget'):
            build(20*n - 1)
        plan = build(20*n)
        self.assertEqual(plan.packed_payload_bytes, 20*n)
        a = tuple(i%9 - 4 for i in range(n))
        b = tuple(i%23 - 13 for i in range(n))
        self.assertEqual(plan.execute(a, b), (sum(x*y for x,y in zip(a,b,strict=True)),))
        compact = prepare_coordinate_selected_values(v, v, (), (),
                       output_coordinates=((n-1,n-1),), max_plan_bytes=16)
        self.assertEqual(compact.packed_payload_bytes, 16)
        self.assertEqual(compact.execute((None,)*(n-1)+(2,), (None,)*(n-1)+(-3,)), (-6,))

    def test_hypersparse_queries_skip_unrequested_products(self):
        n = 100_000
        a = SparseTensor((n, 1), [((i, 0), 1) for i in range(100)])
        b = SparseTensor((1, n), [((0, i), 1) for i in range(100)])
        prepare = prepare_coordinate_contraction
        with self.assertRaisesRegex(ValueError, 'preparation work'):
            prepare(a, b, (1,), (0,), max_prepare_work=225)
        q = prepare(a, b, (1,), (0,), output_coordinates=((3, 4), (3, 99_999)),
                    max_prepare_work=225, max_terms=1)
        self.assertEqual(q.terms, 1)
        self.assertEqual(q.packed_payload_bytes, 28)
        self.assertEqual(q.execute([2]*100, [3]*100).values, (6, 0))

    def test_capacity_ceiling_and_validation(self):
        a = SparseTensor((2,), [((0,), 1), ((1,), 1)])
        b = SparseTensor((2,), [((0,), 1), ((1,), 1)])
        prep = prepare_coordinate_contraction
        for kwargs, error in (
                ({'max_terms': 3}, 'term budget'),
                ({'max_plan_outputs': 3}, 'slot budget'),
                ({'max_plan_bytes': 79}, 'byte budget'),
                ({'max_prepare_work': 7}, 'preparation work'),
                ({'output_coordinates': ((0, 0), (0, 0))}, 'sorted'),
                ({'output_coordinates': ((True, 0),)}, 'valid'),
                ({'output_coordinates': ((0, 2),)}, 'valid')):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, error):
                prep(a, b, (), (), **kwargs)
        plan = prep(a, b, (), (), max_output_entries=1, max_plan_bytes=80, max_prepare_work=8)
        self.assertEqual(plan.packed_payload_bytes, 80)
        with self.assertRaisesRegex(ValueError, 'output entry budget'):
            plan.execute([1, 1], [1, 1])
        self.assertEqual(plan.execute([0, 1], [1, 0]).entries, (((1, 0), 1),))
        with self.assertRaisesRegex(ValueError, 'replacement'):
            plan.execute([1], [1, 1])
        with self.assertRaises(TypeError):
            plan.execute([True, 1], [1, 1])

    def test_canonical_checked_overflow_and_projection_scope(self):
        a = SparseTensor((2, 3), [((0, i), 1) for i in range(3)] + [((1, 0), 1)])
        b = SparseTensor((3, 1), [((i, 0), 1) for i in range(3)])
        prep = prepare_coordinate_contraction
        full = prep(a, b, (1,), (0,))
        q = prep(a, b, (1,), (0,), output_coordinates=((1, 0),))
        huge = 1 << 4095
        left, right = (huge, huge, -huge, 3), (1, 1, 1)
        # Exact final output of the first row fits; the intermediate does not.
        for calc in (lambda: full.execute(left, right),
                     lambda: contract_sparse(replace(a, left), replace(b, right), (1,), (0,))):
            with self.assertRaisesRegex(ValueError, 'coefficient'):
                calc()
        self.assertEqual(q.execute(left, right).values, (3,))
        with self.assertRaisesRegex(ValueError, 'coefficient'):
            full.execute([huge, 0, 0, 1], [2, 0, 0])

    def test_scoped_selected_values_and_packed_byte_limit(self):
        a = SparseTensor((2, 1), [((0, 0), 1), ((1, 0), 1)])
        b = SparseTensor((1, 2), [((0, 0), 1), ((0, 1), 1)])
        full = prepare_coordinate_contraction(a, b, (1,), (0,))
        q = prepare_coordinate_contraction(a, b, (1,), (0,), output_coordinates=((1, 0),))
        view = q.selected_values_plan(max_plan_bytes=16)
        self.assertEqual(view.referenced_input_counts, (1, 1))
        self.assertEqual(view.packed_payload_bytes, 16)
        for unused in (None, float('nan'), 1 << 4096):
            self.assertEqual(view.execute((unused, 2), (Fraction(3, 5), unused)),
                             (Fraction(6, 5),))
            with self.assertRaises((ValueError, TypeError)):
                q.execute((unused, 2), (Fraction(3, 5), unused))
            with self.assertRaises((ValueError, TypeError)):
                view.execute((2, unused), (2, 3))
        with self.assertRaisesRegex(ValueError, 'byte budget'):
            q.selected_values_plan(max_plan_bytes=15)
        with self.assertRaisesRegex(ValueError, 'byte budget'):
            q.selected_values_plan(max_plan_bytes=7)
        with self.assertRaisesRegex(ValueError, 'projected'):
            full.selected_values_plan()
        for x, y in (([1, 2], (1, 2)), ((2,), (1, 2)), ((1, 2), (1, 2, 3))):
            with self.assertRaisesRegex(ValueError, 'immutable tuples'):
                view.execute(x, y)

    def test_selected_fallback_uses_original_fold_and_zero_semantics(self):
        a = SparseTensor((3,), [((i,), 1) for i in range(3)])
        q = prepare_coordinate_contraction(a, a, (0,), (0,), output_coordinates=((),))
        view = q.selected_values_plan()
        huge = 1 << 4095
        for execute in (q.execute, view.execute):
            with self.assertRaisesRegex(ValueError, 'coefficient'):
                execute((huge, huge, -huge), (1, 1, 1))
        self.assertEqual(view.execute((huge, -huge, huge), (1, 1, 1)), (huge,))
        self.assertEqual(view.execute((1, -1, 0), (1, 1, 0)), (0,))
        self.assertEqual(view.execute((Fraction(1, 7), -1, 1), (7, 1, 0)), (0,))
        no_terms = prepare_coordinate_contraction(
            SparseTensor((3,), ()), a, (0,), (0,), output_coordinates=((),))
        self.assertEqual(no_terms.selected_values_plan(max_plan_bytes=0).execute(
            (), (object(), object(), object())), (0,))

    def test_selected_stream_widening_and_original_large_indices(self):
        n = 65_537
        v = SparseTensor((n,), (((i,), 1) for i in range(n)))
        compact = prepare_coordinate_contraction(
            v, v, (), (), output_coordinates=((n-1, n-1),)).selected_values_plan()
        self.assertEqual(compact.packed_payload_bytes, 16)
        invalid_except_last = (object(),) * (n-1) + (2,)
        self.assertEqual(compact.execute(invalid_except_last, invalid_except_last), (4,))
        parent = prepare_coordinate_contraction(v, v, (0,), (0,), output_coordinates=((),))
        wide_bytes = n * (12 + 4 + 4)
        with self.assertRaisesRegex(ValueError, 'byte budget'):
            parent.selected_values_plan(max_plan_bytes=wide_bytes-1)
        widened = parent.selected_values_plan(max_plan_bytes=wide_bytes)
        self.assertEqual(widened.packed_payload_bytes, wide_bytes)
        self.assertEqual(widened.referenced_input_counts, (n, n))
        self.assertEqual(widened.execute((1,) * n, (2,) * n), (2*n,))

    def test_empty_and_scalar(self):
        z, o = SparseTensor((), ()), SparseTensor((), (((), 1),))
        full = prepare_coordinate_contraction(z, o, (), ())
        self.assertEqual(full.execute((), (2,)), z)
        full = prepare_coordinate_contraction(o, o, (), ())
        self.assertEqual(full.execute((2,), (5,)).entries, (((), 10),))
        projected = prepare_coordinate_contraction(z, o, (), (), output_coordinates=((),))
        self.assertEqual(projected.execute((), (2,)), ProjectedContraction((), ((),), (0,)))
        empty = prepare_coordinate_contraction(o, o, (), (), output_coordinates=())
        self.assertEqual(empty.execute((2,), (5,)), ProjectedContraction((), (), ()))


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library not configured')
class NativeProjectedTermsTests(unittest.TestCase):
    def setUp(self):
        self.engine = NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        if self.engine._projected_terms_i64 is None:
            self.skipTest('optional projection symbol unavailable')

    def test_exact_native_and_fallbacks(self):
        a = SparseTensor((2, 3), tuple(((i, k), 1) for i in range(2) for k in range(3)))
        b = SparseTensor((3, 1), tuple(((i, 0), 1) for i in range(3)))
        q = prepare_coordinate_contraction(a, b, (1,), (0,), output_coordinates=((1, 0),))
        view = q.selected_values_plan()
        rng = Random(19776)
        frames = [((None, float('nan'), 1 << 4096) +
                   tuple(rng.randrange(-100, 100) for _ in range(3)),
                   tuple(rng.randrange(-100, 100) for _ in range(3))) for _ in range(70)]
        hi = (1 << 63) - 1
        frames += [((None, None, None, x, y, z), rhs) for x, y, z, rhs in (
            (hi, 1, -hi, (1, 1, 1)),             # overflow in the partial sum
            (hi, hi, 3, (2, -2, 1)),             # overflow in a product
            (-(1 << 63), 0, 0, (1, 1, 1)),       # asymmetric word range
            (1 << 300, 11, 0, (1, 1, 1)),        # unbounded integer path
            (Fraction(3, 7), -1, 2, (7, 3, 1)),  # rational path
        )]
        missing = NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        missing._projected_terms_i64 = None
        capped = NativeEngine(os.environ['GTC_NATIVE_LIBRARY'], max_input_bytes=1, max_output_bytes=1)
        for left, right in frames:
            expected = (sum(x*y for x, y in zip(left[3:], right, strict=True)),)
            for engine in (self.engine, missing, capped):
                self.assertEqual(view.execute(left, right, native=engine), expected)
        with self.assertRaisesRegex(ValueError, 'coefficient'):
            view.execute((None, None, None, 1 << 4095, 1 << 4095, -(1 << 4095)),
                         (1, 1, 1), native=self.engine)

    def test_raw_native_bounds_overflow_and_decoding(self):
        fn = self.engine._projected_terms_i64
        a, b, out = (C.c_int64*2)(2, -3), (C.c_int64*2)(4, 5), (C.c_int64*2)(8, 8)
        for compact, fmt in ((0, '<III'), (1, '<HHI')):
            valid = pack(fmt, 0, 1, 1) + pack(fmt, 1, 0, 1)
            self.assertEqual(fn(valid, len(valid), compact, a, 2, b, 2, out, 2), 0)
            self.assertEqual(tuple(out), (0, -2))
            self.assertEqual(fn(valid, len(valid)-1, compact, a, 2, b, 2, out, 2), 1)
            for i, j, k in ((2, 0, 0), (0, 2, 0), (0, 0, 2)):
                bad = pack(fmt, i, j, k)
                self.assertEqual(fn(bad, len(bad), compact, a, 2, b, 2, out, 2), 1)
        self.assertIsNone(self.engine._run_projected_terms(pack('<HHI', 0, 0, 0), True,
                          [(1 << 63)-1], [2], 1))
        wide_left = [0]*65_537
        wide_left[-1] = -9
        self.assertEqual(self.engine._run_projected_terms(pack('<III', 65536, 0, 1),
                         False, wide_left, [5], 2), (0, -45))
        self.assertEqual(fn(b'', 0, 1, None, 0, None, 0, None, 0), 0)


if __name__ == '__main__':
    unittest.main()
