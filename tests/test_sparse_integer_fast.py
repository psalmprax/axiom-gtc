import os
import random
import unittest
from fractions import Fraction
from axiom_gtc import NativeEngine, SparseTensor, contract_sparse


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class SparseIntegerFastTests(unittest.TestCase):
    def setUp(self):
        self.engine = NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])

    def compare(self, a, b, **kwargs):
        expected = contract_sparse(a, b, [1], [0], **kwargs)
        self.assertEqual(self.engine.contract_sparse(a, b, [1], [0], **kwargs), expected)

    def test_seeded_rectangular_integer_products(self):
        rng = random.Random(90123)
        for _ in range(160):
            m,k,n = (rng.randint(1,12) for _ in range(3))
            def make(r,c):
                return SparseTensor((r,c), (((i,j),rng.choice((-7,-1,1,7)))
                    for i in range(r) for j in range(c) if rng.random()<0.3))
            self.compare(make(m,k),make(k,n))

    def test_overflow_and_fraction_fallback(self):
        for x,y in [(2**62,3), (-(2**63),1), (2**100,2**80), (Fraction(3,7),2), (2**62,1)]:
            a = SparseTensor((1,2), [((0,0),x),((0,1),x)])
            b = SparseTensor((2,1), [((0,0),y),((1,0),y)])
            self.compare(a,b)

    def test_transient_cap_and_cancellation(self):
        a = SparseTensor((2,2), [((0,0),1),((1,0),1),((1,1),-1)])
        b = SparseTensor((2,1), [((0,0),1),((1,0),1)])
        self.compare(a,b,max_output_entries=2,max_multiplications=3)
        for options in ({'max_output_entries':1},{'max_multiplications':2}):
            for f in (contract_sparse,self.engine.contract_sparse):
                with self.assertRaises(ValueError): f(a,b,[1],[0],**options)
        self.compare(a,b)

    def test_wide_sparse_and_empty(self):
        a = SparseTensor((100000,100000), [((99999,99999),-3)])
        b = SparseTensor((100000,100000), [((99999,99999),7)])
        self.compare(a,b)
        self.compare(SparseTensor(a.shape,[]),b,max_multiplications=0,max_output_entries=0)
        self.compare(a,SparseTensor(b.shape,[]),max_multiplications=0,max_output_entries=0)

    def test_constructor_and_native_decoder_rejections(self):
        for entries in ([((1,1),2),((0,0),3),((1,1),4)], [((0,0),True)],
                        [((0,0),2**4096)], [((0,2),1)]):
            with self.assertRaises((ValueError,TypeError)):
                SparseTensor((2,2),entries)
        self.assertEqual(SparseTensor((2,2),[((1,0),1),((0,1),2)]).entries,
                         (((0,1),2),((1,0),1)))
        for rows in (['1,0','1','0,0','1'], ['0,0','1','0,0','2'],
                     ['0,2','1'], ['0,0','0']):
            with self.assertRaises(RuntimeError):
                SparseTensor._from_native_rank2((2,2),rows)
