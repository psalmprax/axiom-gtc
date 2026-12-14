import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from axiom_gtc import NativeEngine, NativeInputLimit, Tensor, SparseTensor


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class InputBudgetTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ['GTC_NATIVE_LIBRARY']

    def engine(self, cap):
        return NativeEngine(self.lib, max_input_bytes=cap)

    def test_exact_aggregate_boundary(self):
        a, b = Tensor((2,), [1, 2]), Tensor((2,), [3, 4])
        self.assertEqual(self.engine(8).contract(a,b,[0],[0]).data,(11,))
        small = self.engine(7)
        with self.assertRaises(NativeInputLimit):
            small.contract(a,b,[0],[0])
        self.assertEqual(small.valuation(8,2),3)
        a = Tensor((1,), [123])
        self.assertEqual(self.engine(8).contract(a,a,[0],[0]).data,(15129,))
        with self.assertRaises(NativeInputLimit):
            self.engine(7).contract(a,a,[0],[0])

    def test_bulk_operation_families(self):
        small = self.engine(3)
        a = SparseTensor((2,), [((0,),1),((1,),2)])
        for name,args in [('crt',([1],[3])), ('crt_recover',([1],[3],0,2)),
                          ('finite_field_rank',([[1,2]],3)),
                          ('smith_invariants',([[1,2]],)), ('smith_form',([[1,2]],)),
                          ('planar_cost_interval',([(0,0),(3,4)],)),
                          ('execute_live_chain',([[[2]],[[3]]],)),
                          ('contract_sparse',(a,a,[0],[0]))]:
            with self.subTest(name=name), self.assertRaises(NativeInputLimit):
                getattr(small,name)(*args)
        self.assertEqual(self.engine(1).chain_plan([2,3,4]).multiplications,24)

    def test_invalid_caps(self):
        for cap in (0,-1,64*1024**2+1,True,1.5):
            with self.assertRaises((ValueError,TypeError)):
                self.engine(cap)

    def test_concurrent_budget_independence(self):
        small,large=self.engine(7),self.engine(8)
        a=Tensor((2,),[2,3])
        def run(i):
            if i%2:
                with self.assertRaises(NativeInputLimit):
                    small.contract(a,a,[0],[0])
            else:
                self.assertEqual(large.contract(a,a,[0],[0]).data,(13,))
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(run,range(128)))
