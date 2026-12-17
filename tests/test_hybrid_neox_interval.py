import os,unittest
from fractions import Fraction as F
import numpy as np
try:
    import torch
    from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
except ImportError:torch=None
from axiom_gtc.neox_interval import unit_rope
class RotaryIntervalTests(unittest.TestCase):
    def test_trigonometric_remainder(self):
        import math
        for t in range(4):
            c,s=unit_rope(t)
            self.assertLessEqual(abs(float(c.lo)-math.cos(t)),1e-15)
            self.assertLessEqual(abs(float(s.lo)-math.sin(t)),1e-15)
            self.assertLess(c.hi-c.lo,F(1,2**60))
        with self.assertRaises(ValueError):unit_rope(4)
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native transformers required')
class NeoXIntervalTests(unittest.TestCase):
    def test_recorded_native_output(self):
        from axiom_gtc.neox_interval import check_neox_output
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(42)
        for parallel in (True,False):
            c=GPTNeoXConfig(vocab_size=16,hidden_size=8,num_hidden_layers=1,num_attention_heads=2,intermediate_size=16,max_position_embeddings=8,rotary_pct=.5,hidden_act='gelu',use_parallel_residual=parallel)
            m=GPTNeoXForCausalLM(c).eval().requires_grad_(False);ids=(1,3,7)
            op=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],capacity=8,bits=32)
            try:y=op.run(np.array(ids,dtype=np.int64))
            finally:op.close()
            r=check_neox_output(m,ids,y)
            self.assertTrue(r['admitted']);self.assertLess(r['error_upper_bound'],F(1,10000))
            y[0,0]+=1
            self.assertFalse(check_neox_output(m,ids,y)['admitted'])
