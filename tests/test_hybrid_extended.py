import os,unittest
try:
    import torch,numpy as np
except ImportError:torch=None
from axiom_gtc.hybrid_factor import discover_integer_factors,FactorProjection
from axiom_gtc.hybrid_plan import ReusableProjection,compile_frozen_fx
from axiom_gtc.hybrid_ops import HybridOperators,weighted_gradient_mean,CudaPacked4
from axiom_gtc.hybrid_neural import calibrate_hybrid_int4

@unittest.skipIf(torch is None,'optional torch/numpy')
class Extended(unittest.TestCase):
    def setUp(self):
        old=torch.get_num_threads();torch.set_num_threads(1);self.addCleanup(torch.set_num_threads,old);self.r=np.random.default_rng(7631)
    def test_exact_factors(self):
        for rank in (1,2,4,8):
            for _ in range(8):
                b=self.r.integers(-1,2,(rank,37),dtype=np.int8);c=self.r.integers(0,2,(29,rank),dtype=np.int8);w=c@b
                if w.min()<-8 or w.max()>7:continue
                if not w.any():continue
                f=discover_integer_factors(w);self.assertIsNotNone(f);a,u,d=f;np.testing.assert_array_equal(a@u.astype(np.int64),d*w.astype(np.int64))
                p=FactorProjection(torch.from_numpy(w))
                for z in (-128,0,127):
                    x=torch.from_numpy(self.r.integers(-128,128,(2,3,37),dtype=np.int8));torch.testing.assert_close(p.apply(x,zero_point=z),(x.long()-z)@torch.from_numpy(w).long().T,rtol=0,atol=0)
        w=np.array([[2,4,6],[1,2,3]],np.int8);c,b,d=discover_integer_factors(w);self.assertEqual(d,2)
        self.assertIsNone(discover_integer_factors(np.eye(17,dtype=np.int8)))
        self.assertIsNone(discover_integer_factors(np.zeros((3,4),np.int8)))
    def test_plan_and_fx(self):
        lib=os.environ.get('GTC_NATIVE_LIBRARY');w=torch.from_numpy(self.r.integers(-8,8,(33,37),dtype=np.int8))
        for kind in ('torch','auto','packed','expanded') if lib else ('torch','auto'):
            with ReusableProjection(w,library=lib,strategy=kind) as p:
                for m in (1,7,32):
                    x=torch.from_numpy(self.r.integers(-128,128,(2,m,37),dtype=np.int8));torch.testing.assert_close(p.apply(x,zero_point=127),(x.long()-127)@w.long().T,rtol=0,atol=0)
            with self.assertRaises(ValueError):p.apply(x)
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.l=torch.nn.Linear(32,128,dtype=torch.float64);self.r=torch.nn.Linear(32,128,dtype=torch.float64)
                with torch.no_grad():self.l.weight.copy_(self.l.weight[:4].clone().repeat(32,1))
            def forward(self,x):return torch.sigmoid(self.l(x)+self.r(x))
        m=Model().eval().requires_grad_(False);g,report=compile_frozen_fx(m);self.assertLess(report[0]['new_bytes'],report[0]['old_bytes']);x=torch.randn(8,32,dtype=torch.float64,requires_grad=True);a,b=g(x),m(x);torch.testing.assert_close(a,b);torch.testing.assert_close(torch.autograd.grad(a.sum(),x)[0],torch.autograd.grad(b.sum(),x)[0])
    def test_factor_calibration(self):
        w=torch.from_numpy(self.r.integers(0,2,(256,3),dtype=np.int8)@self.r.integers(-1,2,(3,256),dtype=np.int8))
        a,b,c=[torch.from_numpy(self.r.integers(-128,128,(7,256),dtype=np.int8)) for _ in range(3)]
        p,e=calibrate_hybrid_int4(w,a,b,include_factor=True,objective='storage',rounds=3)
        with p:
            self.assertIn('factor',e['payload_bytes'])
            torch.testing.assert_close(p.apply(c),c.long()@w.long().T,rtol=0,atol=0)
    def test_conv_autograd(self):
        lib=os.environ.get('GTC_CONV_LIBRARY') or os.environ.get('GTC_NATIVE_LIBRARY')
        if not lib:self.skipTest('native library missing')
        h=HybridOperators(lib)
        for d in (1,2,3):
            x=torch.randn(2,4,*((5,)*d),dtype=torch.float64,requires_grad=True);w=torch.randn(6,2,*((3,)*d),dtype=torch.float64,requires_grad=True);bias=torch.randn(6,dtype=torch.float64,requires_grad=True)
            kw=dict(groups=2,stride=2,padding=2,dilation=2);a=h.convolution(x,w,bias,native=True,**kw);b=h.convolution(x,w,bias,**kw);torch.testing.assert_close(a,b)
            for u,v in zip(torch.autograd.grad(a.square().sum(),(x,w,bias)),torch.autograd.grad(b.square().sum(),(x,w,bias))):torch.testing.assert_close(u,v)
    def test_optional_cuda(self):
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        w=torch.ones((128,256),dtype=torch.int8,device='cuda');x=torch.randint(-128,128,(7,256),dtype=torch.int8,device='cuda');ref=(x.double()@w.double().T).long()
        with ReusableProjection(w,strategy='factor') as p:torch.testing.assert_close(p.apply(x),ref,rtol=0,atol=0)
        lib=os.environ.get('GTC_CUDA_LIBRARY')
        if lib:torch.testing.assert_close(CudaPacked4(lib,w).apply(x),ref,rtol=0,atol=0)

    def test_registered_attention_graph(self):
        from axiom_gtc.hybrid_library import register_native_attention
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        if not lib:self.skipTest('native library missing')
        op=register_native_attention();self.assertIs(op,register_native_attention())
        for causal in (False,True):
            q=torch.randn(1,2,7,5,dtype=torch.float64,requires_grad=True)
            k=torch.randn(1,2,7 if causal else 9,5,dtype=torch.float64,requires_grad=True)
            v=torch.randn(1,2,k.shape[2],3,dtype=torch.float64,requires_grad=True)
            ref=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=causal)
            def f(a,b,c):return op(a,b,c,lib,causal)
            compiled=torch.compile(f,backend='eager',fullgraph=True)
            for run in (f,compiled):
                y=run(q,k,v);torch.testing.assert_close(y,ref)
                for a,b in zip(torch.autograd.grad(y.square().sum(),(q,k,v)),torch.autograd.grad(ref.square().sum(),(q,k,v),retain_graph=True)):torch.testing.assert_close(a,b)
