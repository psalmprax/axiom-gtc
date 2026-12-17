import os,unittest
try:import numpy as np
except ImportError:np=None
from axiom_gtc.neural_backend import NeuralCPU,pack_int4,blocked_attention

@unittest.skipUnless(np is not None and os.environ.get('GTC_NATIVE_LIBRARY'),'optional numpy/native library')
class NeuralNativeTests(unittest.TestCase):
    def test_exact_native(self):
        import itertools
        r=np.random.default_rng(631);e=NeuralCPU(os.environ['GTC_NATIVE_LIBRARY'])
        for d in (1,2,3):
            for groups in (1,2):
                x=r.integers(-128,128,(2,2*groups,*((5,)*d)),dtype=np.int8)
                w=r.integers(-8,8,(3*groups,2,*((3,)*d)),dtype=np.int8);w[r.random(w.shape)<.8]=0
                for st,di,pa,z in ((1,1,1,0),(2,2,2,-7)):
                    y=e.cross_correlation(x,w,stride=st,dilation=di,padding=pa,groups=groups,zero_point=z)
                    ref=np.zeros_like(y)
                    for n in range(2):
                        for o in range(3*groups):
                            for p in itertools.product(*(range(s) for s in y.shape[2:])):
                                for c in range(2):
                                    for k in itertools.product(range(3),repeat=d):
                                        i=tuple(a*st+b*di-pa for a,b in zip(p,k))
                                        if all(0<=a<5 for a in i):ref[(n,o,*p)]+=(int(x[(n,o//3*2+c,*i)])-z)*int(w[(o,c,*k)])
                    np.testing.assert_array_equal(y,ref)
        for k in (1,3,8,31,64):
            x=r.integers(-128,128,(8,k),dtype=np.int8);w=r.integers(-8,8,(7,k),dtype=np.int8)
            ref=(x.astype(np.int64)-3)@w.astype(np.int64).T
            np.testing.assert_array_equal(e.linear_int4(x,pack_int4(w),k,zero_point=3),ref)
            np.testing.assert_array_equal(e.linear_int8(x,w,zero_point=3),ref)
        with self.assertRaises(ValueError):e.linear_int4(np.ones((1,1),np.int8),np.array([[255]],np.uint8),1)
        with self.assertRaises(ValueError):pack_int4(np.array([[8]],np.int8))
        with self.assertRaises(ValueError):e.cross_correlation(np.ones((1,1,2),np.int8),np.ones((1,1,3),np.int8))
    def test_attention_backward(self):
        try:import torch
        except ImportError:self.skipTest('optional torch')
        torch.manual_seed(631)
        for causal in (False,True):
            q,k,v=[torch.randn(2,2,7,5,dtype=torch.float64,requires_grad=True) for _ in range(3)]
            a=blocked_attention(q,k,v,block=3,causal=causal);b=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=causal)
            torch.testing.assert_close(a,b)
            ga=torch.autograd.grad(a.square().sum(),(q,k,v));gb=torch.autograd.grad(b.square().sum(),(q,k,v))
            for x,y in zip(ga,gb):torch.testing.assert_close(x,y)
