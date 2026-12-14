import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from axiom_gtc import NativeEngine, NativeOutputLimit, IsolatedNativeEngine, NativeWorkerError, Tensor, SparseTensor


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class OutputBudgetTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ['GTC_NATIVE_LIBRARY']
        self.small = NativeEngine(self.lib, max_output_bytes=2)
        self.large = NativeEngine(self.lib)

    def test_exact_boundary_and_recovery(self):
        a, b = Tensor((2,), [1, 2]), Tensor((2,), [1, 3])
        self.assertEqual(self.small.contract(a,b,[0],[0]).data,(7,))
        with self.assertRaises(NativeOutputLimit):
            self.small.contract(a,b,[],[])
        self.assertEqual(self.large.contract(a,b,[],[]).data,(1,3,2,6))
        self.assertEqual(self.small.contract(a,b,[0],[0]).data,(7,))
        for cap in (0,-1,64*1024**2+1,True,1.5):
            with self.assertRaises((ValueError,TypeError)):
                NativeEngine(self.lib,max_output_bytes=cap)

    def test_multientry_and_arithmetic(self):
        a=SparseTensor((2,), [((0,),1),((1,),2)])
        for name,args in [('crt',([1,1],[3,5])), ('contract_sparse',(a,a,[],[])),
                          ('execute_live_chain',([[[2]],[[3]]],)),
                          ('smith_form',([[6,0],[0,10]],)),
                          ('planar_cost_interval',([(0,0),(3,4)],))]:
            with self.subTest(name=name), self.assertRaises(NativeOutputLimit):
                getattr(self.small,name)(*args)
            self.assertIsNotNone(getattr(self.large,name)(*args))

    def test_per_thread_limits(self):
        a=Tensor((2,),[2,3])
        def compute(i):
            if i%2:
                with self.assertRaises(NativeOutputLimit): self.small.contract(a,a,[],[])
            else:
                self.assertEqual(self.large.contract(a,a,[],[]).data,(4,6,6,9))
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(compute,range(128)))

    @unittest.skipUnless(sys.platform.startswith('linux'),'Linux required')
    def test_worker_native_output_rejection(self):
        worker=IsolatedNativeEngine(self.lib,transfer_bytes=512)
        a=Tensor((10,),[10**8]*10)
        with self.assertRaisesRegex(NativeWorkerError,'output exceeded'):
            worker.contract(a,a,[],[])
        self.assertEqual(worker.valuation(8,2),3)
