import os
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from axiom_gtc import NativeEngine, NativeOutputLimit, NativeInputLimit, CSRMatrixI64, SparseTensor


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class CSRPlanTests(unittest.TestCase):
    def setUp(self):
        self.lib=os.environ['GTC_NATIVE_LIBRARY']
        self.e=NativeEngine(self.lib)
        self.a=CSRMatrixI64.from_sparse(SparseTensor((1,2),[((0,0),2),((0,1),-2)]))
        self.b=CSRMatrixI64.from_sparse(SparseTensor((2,2),[((0,0),3),((0,1),5),((1,0),3)]))

    def test_reuse_values_and_lifecycle(self):
        with self.e.prepare_csr_i64(self.a,self.b) as plan:
            self.assertEqual((plan.symbolic_nnz,plan.matching_products),(2,3))
            self.assertEqual(plan.execute().to_sparse().entries,(((0,1),10),))
            self.assertEqual(plan.execute(array('q',[1,1]),array('q',[3,5,3])).to_sparse().entries,
                             (((0,0),6),((0,1),5)))
            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(lambda _:plan.execute().values.tolist(),range(16))),[[10]]*16)
        plan.close()
        with self.assertRaises(ValueError):plan.execute()

    def test_symbolic_resource_contract_and_numeric_rejection(self):
        with self.assertRaises(ValueError):self.e.prepare_csr_i64(self.a,self.b,max_output_entries=1)
        with self.assertRaises(ValueError):self.e.prepare_csr_i64(self.a,self.b,max_multiplications=2)
        with self.e.prepare_csr_i64(self.a,self.b) as plan:
            for opts in ({'max_output_entries':1},{'max_multiplications':2}):
                with self.assertRaises(ValueError):plan.execute(**opts)
            for vals in (array('q',[0,1]),array('q',[2**62,1]),array('q',[1]),array('i',[1,2])):
                with self.assertRaises(ValueError):plan.execute(vals)
            self.assertEqual(plan.execute().values.tolist(),[10])
        with NativeEngine(self.lib,max_output_bytes=31).prepare_csr_i64(self.a,self.b) as plan:
            with self.assertRaises(NativeOutputLimit):plan.execute()
        with NativeEngine(self.lib,max_output_bytes=32).prepare_csr_i64(self.a,self.b) as plan:
            self.assertEqual(plan.execute().values.tolist(),[10])
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=39).prepare_csr_i64(self.a,self.b)

    def test_empty_plan(self):
        a=CSRMatrixI64.from_sparse(SparseTensor((1,2),[]))
        with self.e.prepare_csr_i64(a,self.b,max_output_entries=0,max_multiplications=0) as plan:
            self.assertEqual((plan.symbolic_nnz,plan.matching_products),(0,0))
            self.assertEqual(plan.execute(max_output_entries=0,max_multiplications=0).row_offsets.tolist(),[0,0])
