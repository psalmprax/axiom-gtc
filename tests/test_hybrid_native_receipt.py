import os,unittest
from fractions import Fraction as F
import numpy as np
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native and torch required')
class NativeReceiptTests(unittest.TestCase):
    def test_native_receipt(self):
        from axiom_gtc.compressed_lm import CompressedLM
        from axiom_gtc.native_receipt import certify_native,check_output
        from axiom_gtc.interval_sequence import certify_sequence
        torch.manual_seed(47);m=CompressedLM(8,4,4,1,2,2,4).eval().requires_grad_(False);ids=(1,3)
        for lib in filter(None,(os.environ['GTC_NATIVE_LIBRARY'],os.environ.get('GTC_RUST_LATENT_LIBRARY'))):
            receipt,y=certify_native(m,ids,lib)
            self.assertTrue(receipt['admitted']);self.assertLessEqual(receipt['error_upper_bound'],F(1,10000))
            self.assertEqual(len(receipt['library_sha256']),64)
            intervals,_=certify_sequence(m,ids);y[0,0]+=1
            self.assertFalse(check_output(intervals,y,F(1,10000))['admitted'])

    def test_receipt_replay_and_strict_admission(self):
        from axiom_gtc.compressed_lm import CompressedLM
        from axiom_gtc.native_receipt import run_certified,verify_native_receipt
        torch.manual_seed(47);m=CompressedLM(8,4,4,1,2,2,4).eval().requires_grad_(False);ids=(1,3)
        receipt,y=run_certified(m,ids,os.environ['GTC_NATIVE_LIBRARY'])
        self.assertFalse(y.flags.writeable);self.assertTrue(verify_native_receipt(m,ids,y,receipt))
        bad=dict(receipt,error_upper_bound=F(0));self.assertFalse(verify_native_receipt(m,ids,y,bad))
        z=y.copy();z[0,0]+=1
        self.assertFalse(verify_native_receipt(m,ids,z,receipt))
        self.assertFalse(verify_native_receipt(m,(1,2),y,receipt))
        self.assertFalse(verify_native_receipt(m,ids,y,receipt,max_budget=F(0)))
        with self.assertRaises(ArithmeticError):run_certified(m,ids,os.environ['GTC_NATIVE_LIBRARY'],budget=F(0))
