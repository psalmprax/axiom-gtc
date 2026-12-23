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
    def test_fractional_rotary_frequencies(self):
        from axiom_gtc.neox_interval import rotary_frequency,rotary_interval
        import math
        theta=F(10000)
        for rot in (2,4,6,8):
            for j in range(rot//2):
                f=rotary_frequency(theta,rot,j)
                self.assertLessEqual(f.lo**rot*theta**(2*j),1)
                self.assertGreaterEqual(f.hi**rot*theta**(2*j),1)
                for pos in range(4):
                    c,s=rotary_interval(pos,theta,rot,j)
                    ref=pos*10000**(-2*j/rot)
                    self.assertLess(abs(float(c.lo)-math.cos(ref)),1e-14)
                    self.assertLess(abs(float(s.lo)-math.sin(ref)),1e-14)
                    self.assertLess(c.hi-c.lo,F(1,2**60))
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

    def test_multifrequency_native_cached_output(self):
        from axiom_gtc.neox_interval import check_neox_output
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(7)
        for rotary in (.5,1.):
            c=GPTNeoXConfig(vocab_size=16,hidden_size=8,num_hidden_layers=1,num_attention_heads=1,intermediate_size=16,max_position_embeddings=8,rotary_pct=rotary,hidden_act='gelu')
            m=GPTNeoXForCausalLM(c).eval().requires_grad_(False);ids=(1,3,7,9)
            op=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],capacity=8,bits=32)
            try:y=np.concatenate([op.run(np.array([k],np.int64)) for k in ids])
            finally:op.close()
            self.assertTrue(check_neox_output(m,ids,y)['admitted'])

    def test_strict_neox_receipt_and_replay(self):
        from axiom_gtc.neox_interval import run_certified_neox,verify_neox_receipt
        torch.manual_seed(17)
        c=GPTNeoXConfig(vocab_size=16,hidden_size=8,num_hidden_layers=1,num_attention_heads=1,intermediate_size=16,max_position_embeddings=8,rotary_pct=.5,hidden_act='gelu')
        m=GPTNeoXForCausalLM(c).eval().requires_grad_(False);ids=(1,3,7,9)
        for bits in (32,16):
            r,y=run_certified_neox(m,ids,os.environ['GTC_NATIVE_LIBRARY'],bits=bits,cached=True,budget=F(1,1000))
            self.assertFalse(y.flags.writeable)
            self.assertTrue(verify_neox_receipt(m,ids,y,r,max_budget=F(1,1000)))
            self.assertFalse(verify_neox_receipt(m,ids,y,dict(r,error_upper_bound=F(0)),max_budget=F(1,1000)))
            z=y.copy();z[0,0]+=1
            self.assertFalse(verify_neox_receipt(m,ids,z,r,max_budget=F(1,1000)))
            self.assertFalse(verify_neox_receipt(m,(1,3,7,8),y,r,max_budget=F(1,1000)))
