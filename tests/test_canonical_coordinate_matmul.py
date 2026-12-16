from fractions import Fraction
from itertools import product
import os
from random import Random
import unittest

from axiom_gtc import NativeEngine, SparseTensor, prepare_canonical_coordinate_matmul, prepare_coordinate_selected_values
from axiom_gtc.bounds import MAX_BITS


class CanonicalMatmulTests(unittest.TestCase):
    def test_seeded_mixed_rectangles_match_independent_oracle(self):
        rng=Random(892340)
        native=NativeEngine(os.environ['GTC_NATIVE_LIBRARY']) if os.environ.get('GTC_NATIVE_LIBRARY') else None
        for trial in range(250):
            m,k,n=(rng.randint(1,6) for _ in range(3))
            a=tuple(ij for ij in product(range(m),range(k)) if rng.randrange(3))
            b=tuple(ij for ij in product(range(k),range(n)) if rng.randrange(3))
            q=tuple(ij for ij in product(range(m),range(n)) if rng.randrange(2))
            p=prepare_canonical_coordinate_matmul((m,k),(k,n),a,b,output_coordinates=q)
            old=prepare_coordinate_selected_values(
                SparseTensor((m,k),((ij,1) for ij in a)),
                SparseTensor((k,n),((ij,1) for ij in b)),(1,),(0,),output_coordinates=q)
            for denom in (1,3,7):
                def values(count):
                    return tuple(rng.randrange(-17,18) if denom==1 else
                                 Fraction(rng.randrange(-11,12),rng.choice((1,2,denom))) for _ in range(count))
                left,right=values(len(a)),values(len(b))
                da,db=dict(zip(a,left,strict=True)),dict(zip(b,right,strict=True))
                expected=tuple(sum(da.get((i,h),0)*db.get((h,j),0) for h in range(k)) for i,j in q)
                self.assertEqual(p.execute(left,right,native=native),expected)
                self.assertEqual(old.execute(left,right,native=native),expected)

    def test_caps_and_incorrect_coordinates(self):
        a=((0,0),(0,1))
        b=((0,0),(1,0))
        opts=dict(output_coordinates=((0,0),))
        self.assertEqual(prepare_canonical_coordinate_matmul(
            (1,2),(2,1),a,b,**opts,max_terms=2,max_prepare_work=7,max_plan_bytes=32).execute((1,3),(2,4)),(14,))
        for kw,match in (({'max_terms':1},'term'),({'max_prepare_work':6},'work'),
                         ({'max_plan_bytes':31},'packed byte'),({'max_plan_outputs':0},'tuples')):
            with self.assertRaisesRegex(ValueError,match):
                prepare_canonical_coordinate_matmul((1,2),(2,1),a,b,**opts,**kw)
        for args in (((1,2),(3,1),a,b),((1,2),(2,1),list(a),b),((1,2),(2,1),a[::-1],b),
                     ((1,2),(2,1),a,((0,0),(0,0))),((1,2),(2,1),((False,0),),b)):
            with self.assertRaises(ValueError):
                prepare_canonical_coordinate_matmul(*args,**opts)

    def test_partial_overflow_order_and_scoped_validation(self):
        a=((0,0),(0,1),(0,2),(1,0))
        b=((0,0),(1,0),(2,0))
        p=prepare_canonical_coordinate_matmul((2,3),(3,1),a,b,output_coordinates=((0,0),))
        huge=1<<(MAX_BITS-1)
        self.assertEqual(p.execute((huge,-huge,1,object()),(1,1,1)),(1,))
        with self.assertRaisesRegex(ValueError,'coefficient'):
            p.execute((huge,huge,-huge,object()),(1,1,1))
        empty=prepare_canonical_coordinate_matmul((2,3),(3,1),a,b,output_coordinates=())
        self.assertEqual(empty.execute((None,)*4,(None,)*3),())
