import os
import unittest
try:
    import numpy as np
    import torch
except ImportError:
    torch=None
from axiom_gtc.hybrid_neural import calibrate_hybrid_int4,compile_frozen_sequential,hybrid_attention,_signed_rows

@unittest.skipIf(torch is None,'optional torch and numpy')
class HybridTests(unittest.TestCase):
    def setUp(self):
        self.old_threads=torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,self.old_threads)
        self.r=torch.Generator().manual_seed(631)
    def rand(self,shape,lo=-128,hi=128):return torch.randint(lo,hi,shape,dtype=torch.int8,generator=self.r)
    def test_signed_certificate_and_dispatch(self):
        w=np.array([[-8,1],[-8,1],[0,0],[1,-7],[-1,7]],np.int8)
        u,i,s=_signed_rows(w);np.testing.assert_array_equal(u[i]*s[:,None],w)
        self.assertEqual(len(u),3)
        for lib in (None,os.environ.get('GTC_NATIVE_LIBRARY')):
            for n,o in ((1,17),(13,33),(65,128),(256,256)):
                base=self.rand((3,n),-7,8);w=torch.cat((base,-base),0)[torch.arange(o)%6]
                a,b,c=[self.rand((5,n)) for _ in range(3)]
                for z in (-128,0,127):
                    for objective in ('latency','storage'):
                        p,e=calibrate_hybrid_int4(w,a,b,library=lib,zero_point=z,rounds=3,objective=objective)
                        with p:
                            torch.testing.assert_close(p.apply(c),(c.long()-z)@w.long().T,rtol=0,atol=0)
                            self.assertEqual(p.storage_bytes,e['payload_bytes'][p.route])
                            with self.assertRaises(ValueError):p.apply(c[:1])
                        with self.assertRaises(ValueError):p.apply(c)
    def test_frozen_graph(self):
        nn=torch.nn
        torch.manual_seed(631)
        a=nn.Linear(32,128,dtype=torch.float64);b=nn.Linear(128,12,dtype=torch.float64)
        with torch.no_grad():a.weight.copy_(a.weight[:4].clone().repeat(32,1))
        m=nn.Sequential(a,nn.ReLU(),b).eval()
        with self.assertRaises(ValueError):compile_frozen_sequential(m)
        m.requires_grad_(False);g,report=compile_frozen_sequential(m)
        self.assertLess(report[0]['new_bytes'],report[0]['old_bytes'])
        for shape in ((7,32),(2,3,32)):
            x=torch.randn(*shape,dtype=torch.float64,requires_grad=True)
            y=g(x);z=m(x);torch.testing.assert_close(y,z)
            torch.testing.assert_close(torch.autograd.grad(y.sum(),x)[0],torch.autograd.grad(z.sum(),x)[0])
        with self.assertRaises(ValueError):compile_frozen_sequential(nn.Sequential(nn.Dropout()).eval())
    def test_attention(self):
        from axiom_gtc.neural_parity import AttentionCPU
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        for causal in (False,True):
            q,k,v=[torch.randn(2,2,7,5,dtype=torch.float64,requires_grad=True,generator=self.r) for _ in range(3)]
            ref=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=causal)
            for native in (None,AttentionCPU(lib)) if lib else (None,):
                z=hybrid_attention(q,k,v,causal=causal,native=native);torch.testing.assert_close(z,ref)
                for a,b in zip(torch.autograd.grad(z.square().sum(),(q,k,v)),torch.autograd.grad(ref.square().sum(),(q,k,v),retain_graph=True)):torch.testing.assert_close(a,b)
    def test_invalid_calibration(self):
        w=self.rand((7,13),-8,8);a=self.rand((5,13));b=self.rand((5,13))
        with self.assertRaises(ValueError):calibrate_hybrid_int4(w,a,a)
        with self.assertRaises(ValueError):calibrate_hybrid_int4(w.float(),a,b)
        with self.assertRaises(ValueError):calibrate_hybrid_int4(w,a,b,zero_point=True)
    def test_native_gather_atomic_rejection(self):
        import ctypes as C
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        if not lib:self.skipTest('native library not configured')
        f=C.CDLL(lib).gtc_neural_signed_gather_i64;f.argtypes=[C.c_void_p]*4+[C.c_size_t]*5;f.restype=C.c_int
        x=np.array([[1,-2],[3,4]],np.int64);ids=np.array([1,0,1],np.int64);sign=np.array([1,-1,1],np.int64);y=np.full((2,3),999,np.int64)
        def call():return f(x.ctypes.data,ids.ctypes.data,sign.ctypes.data,y.ctypes.data,2,2,3,4,6)
        self.assertEqual(call(),0);np.testing.assert_array_equal(y,x[:,ids]*sign)
        for invalid in ('index','sign','overflow'):
            y.fill(999);ids[0]=1;sign[0]=1;x[0,0]=1
            if invalid=='index':ids[0]=2
            elif invalid=='sign':sign[0]=0
            else:x[0,0]=-(2**63)
            self.assertEqual(call(),1);self.assertTrue((y==999).all())
