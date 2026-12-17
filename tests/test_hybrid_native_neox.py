import os,unittest
import numpy as np
try:
    import torch
    from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native transformers required')
class NativeNeoXTests(unittest.TestCase):
    def test_prefill_and_cache(self):
        from axiom_gtc.native_neox import NativeNeoX
        torch.manual_seed(77)
        for parallel in (True,False):
            c=GPTNeoXConfig(vocab_size=97,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=64,rotary_pct=.5,use_parallel_residual=parallel,hidden_act='gelu')
            m=GPTNeoXForCausalLM(c).eval().requires_grad_(False)
            x=np.arange(41,dtype=np.int64)%97
            with torch.no_grad():ref=m(torch.from_numpy(x)[None],use_cache=False).logits[0].numpy()
            op=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],capacity=64);q=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],bits=8,capacity=32)
            try:
                np.testing.assert_allclose(op.run(x),ref,atol=5e-5,rtol=5e-5)
                op.reset();z=np.concatenate([op.run(x[:8]),*[op.run(x[i:i+1]) for i in range(8,41)]])
                np.testing.assert_allclose(z,ref,atol=5e-5,rtol=5e-5)
                self.assertLess(q.weight_bytes,op.weight_bytes);err8=float(np.max(np.abs(q.run(x)-ref)));self.assertLess(err8,.05)
                r=NativeNeoX(m,os.environ['GTC_NATIVE_LIBRARY'],bits=16,capacity=64)
                try:
                    self.assertLess(r.weight_bytes,op.weight_bytes);self.assertLess(float(np.max(np.abs(r.run(x)-ref))),err8)
                    r.reset();z=r.run(x,last_only=True);r.reset();np.testing.assert_allclose(z,r.run(x)[-1:],atol=1e-5,rtol=1e-5)
                finally:r.close()
            finally:op.close();q.close()
