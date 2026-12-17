import os,unittest
import numpy as np
from axiom_gtc.tensor_train import discover_tensor_train
try:
    import torch
except ImportError:torch=None

class TensorTrainTests(unittest.TestCase):
    def test_rank_two_exact(self):
        a=np.array([1,0,-1,2],dtype=np.int8);b=np.array([0,1,1,-1],dtype=np.int8)
        x=a[:,None,None,None]*a[None,:,None,None]*b[None,None,:,None]*a[None,None,None,:]+b[:,None,None,None]*b[None,:,None,None]*a[None,None,:,None]*b[None,None,None,:]
        p=discover_tensor_train(x,max_rank=2);self.assertIsNotNone(p);self.assertTrue(p.verify(x));self.assertLess(p.stored_coefficients,x.size)
        self.assertIsNone(discover_tensor_train(x,max_rank=1))
        z=x.copy();z[0,0,0,0]+=1;self.assertFalse(p.verify(z))
    def test_zero(self):
        x=np.zeros((4,4,4),dtype=np.int8);p=discover_tensor_train(x);self.assertIsNotNone(p);self.assertTrue(p.verify(x))

@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'optional native torch')
class NativeCacheTests(unittest.TestCase):
    def test_native_grouped(self):
        from axiom_gtc.adaptive_kv import AdaptiveKVCache
        torch.manual_seed(81)
        for u in (1,5,31):
            q=torch.randn(31,9,dtype=torch.float64);k=torch.randn(u,9,dtype=torch.float64)[torch.arange(31)%u];v=torch.randn(31,7,dtype=torch.float64)
            p=AdaptiveKVCache(9,7,max_tokens=31,library=os.environ['GTC_NATIVE_LIBRARY'])
            ref=torch.nn.functional.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],is_causal=True)[0,0]
            for i in range(31):torch.testing.assert_close(p.step(q[i],k[i],v[i]),ref[i],atol=1e-12,rtol=1e-12)
            self.assertEqual(p.used,u);self.assertEqual(p.route,'sdpa_unique' if u==31 else 'native_grouped')
        p=AdaptiveKVCache(1,1,max_tokens=3,library=os.environ['GTC_NATIVE_LIBRARY'])
        q=k=torch.ones(1,dtype=torch.float64);v=torch.tensor([1e308],dtype=torch.float64)
        p.step(q,k,v)
        with self.assertRaises(ValueError):p.step(q,k,v)
        self.assertEqual(p.size,1);self.assertEqual(p.used,1)
