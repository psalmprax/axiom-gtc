import os,unittest,copy
try:import numpy as np
except ImportError:np=None
from axiom_gtc.neural_backend import NeuralCPU,pack_int4
from axiom_gtc.prepared_neural import PreparedLinear,PreparedConv
from axiom_gtc.prepared_attention import PreparedAttention

@unittest.skipUnless(np is not None and os.environ.get('GTC_NATIVE_LIBRARY'),'optional numpy/native library')
class PreparedNeuralTests(unittest.TestCase):
    def test_linear_exact_tails_and_lifetime(self):
        r=np.random.default_rng(7631);e=NeuralCPU(os.environ['GTC_NATIVE_LIBRARY'])
        for n in (1,3,4,5,15,16,17,63,64,65,257,65536):
            for o in (1,15,16,17,33):
                x=r.integers(-128,128,(5,n),dtype=np.int8);w=r.integers(-128,128,(o,n),dtype=np.int8)
                if n==65536:x.fill(-128);w.fill(-128)
                for z in (-128,127):
                    ref=(x.astype(np.int64)-z)@w.astype(np.int64).T
                    np.testing.assert_array_equal(e.linear_int8(x,w,zero_point=z),ref)
                    with PreparedLinear(e,w) as p:np.testing.assert_array_equal(p.apply(x,zero_point=z),ref)
                    v=np.clip(w,-8,7);ref=(x.astype(np.int64)-z)@v.astype(np.int64).T
                    with PreparedLinear(e,pack_int4(v),bits=4,in_features=n) as p:np.testing.assert_array_equal(p.apply(x,zero_point=z),ref)
        w=np.ones((3,5),np.int8);p=PreparedLinear(e,w);w.fill(0)
        np.testing.assert_array_equal(p.apply(np.ones((1,5),np.int8)),[[5,5,5]])
        with self.assertRaises(TypeError):copy.copy(p)
        p.close();p.close()
        with self.assertRaises(ValueError):p.apply(np.ones((1,5),np.int8))
        with self.assertRaises(ValueError):PreparedLinear(e,np.array([[255]],np.uint8),bits=4,in_features=1)
    def test_prepared_conv(self):
        r=np.random.default_rng(7631);e=NeuralCPU(os.environ['GTC_NATIVE_LIBRARY'])
        for d in (1,2,3):
            for i in range(10):
                x=r.integers(-128,128,(2,3,*((7,)*d)),dtype=np.int8);w=r.integers(-128,128,(5,3,*((3,)*d)),dtype=np.int8)
                st=tuple(map(int,r.integers(1,3,d)));di=tuple(map(int,r.integers(1,3,d)));pa=(2,)*d;z=int(r.integers(-128,128))
                ref=e.cross_correlation(x,w,stride=st,dilation=di,padding=pa,zero_point=z)
                with PreparedConv(e,w) as p:np.testing.assert_array_equal(p.apply(x,stride=st,dilation=di,padding=pa,zero_point=z),ref)
    def test_optional_attention(self):
        try:import torch
        except ImportError:self.skipTest('optional torch')
        torch.manual_seed(631)
        for dt in (torch.float32,torch.float64):
            for n,u in ((7,1),(17,4),(32,32),(128,8)):
                k=torch.randn(2,3,u,11,dtype=dt)[:,:,torch.arange(n)%u];v=torch.randn(2,3,n,13,dtype=dt);q=torch.randn(2,3,19,11,dtype=dt)
                p=PreparedAttention(k,v);torch.testing.assert_close(p.apply(q),torch.nn.functional.scaled_dot_product_attention(q,k,v),rtol=3e-5,atol=3e-6)
        with self.assertRaises(ValueError):PreparedAttention(k.requires_grad_(),v)
