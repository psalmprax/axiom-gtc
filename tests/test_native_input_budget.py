import ctypes as C
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from axiom_gtc import NativeEngine, NativeInputLimit


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class NativeInputBudgetTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ['GTC_NATIVE_LIBRARY']

    def engine(self, cap):
        return NativeEngine(self.lib, max_input_bytes=cap)

    def test_scalar_exact_boundary_and_recovery(self):
        self.assertEqual(self.engine(5).valuation(1024,2),10)
        small=self.engine(4)
        with self.assertRaises(NativeInputLimit):
            small.valuation(1024,2)
        self.assertEqual(small.valuation(8,2),3)
        with self.assertRaises(NativeInputLimit):
            self.engine(3).padic_ring(3,2,4,operation='mul',b=5)
        self.assertEqual(self.engine(4).padic_ring(3,2,4,operation='mul',b=5),15)

    def test_combined_scalar_bulk(self):
        self.assertEqual(self.engine(8).crt_recover([1],[3],0,2),1)
        with self.assertRaises(NativeInputLimit):
            self.engine(7).crt_recover([1],[3],0,2)
        with self.assertRaises(NativeInputLimit):
            self.engine(11).rational_reconstruct(41,101,5,10)
        self.assertEqual(self.engine(12).rational_reconstruct(41,101,5,10).numerator,3)

    def test_direct_abi_and_restoration(self):
        large=self.engine(64*1024**2)
        lib=large._lib
        default=lib.gtc_exchange_input_limit(1)
        try:
            out=C.c_int64(99)
            self.assertEqual(lib.gtc_valuation(b'8',2,C.byref(out)),5)
            self.assertEqual(out.value,99)
            self.assertEqual(large.valuation(8,2),3)
            self.assertEqual(lib.gtc_valuation(b'8',2,C.byref(out)),5)
            self.assertEqual(lib.gtc_exchange_input_limit(0),0)
        finally:
            lib.gtc_exchange_input_limit(default)
        self.assertEqual(large.valuation(8,2),3)

    def test_thread_local_scalar_limits(self):
        small,large=self.engine(1),self.engine(2)
        def run(i):
            if i%2:
                with self.assertRaises(NativeInputLimit):
                    small.valuation(8,2)
            else:
                self.assertEqual(large.valuation(8,2),3)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(run,range(128)))
