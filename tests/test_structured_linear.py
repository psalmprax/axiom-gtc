import os,unittest
try:import numpy as np
except ImportError:np=None
from axiom_gtc.neural_backend import NeuralCPU,pack_int4
from axiom_gtc.structured_linear import Int4Projection,TiedCPU,tied_linear_torch

@unittest.skipUnless(np is not None and os.environ.get('GTC_NATIVE_LIBRARY'),'optional numpy/native library')
class StructuredLinearTests(unittest.TestCase):
    def test_native_forward_backward_and_plan(self):
        r=np.random.default_rng(631);lib=os.environ['GTC_NATIVE_LIBRARY'];e=NeuralCPU(lib);b=TiedCPU(lib)
        for _ in range(20):
            rows,n,u=map(int,r.integers(1,17,3));ids=r.integers(0,u,u*3,dtype=np.uint32)
            x=r.integers(-128,128,(2,rows,n),dtype=np.int8);w=r.integers(-8,8,(u,n),dtype=np.int8)[ids]
            p=Int4Projection.prepare(w)
            self.assertLessEqual(p.storage_bytes,pack_int4(w).nbytes)
            np.testing.assert_array_equal(p.apply(e,x,zero_point=7),(x.astype(np.int64)-7)@w.astype(np.int64).T)
            a=r.normal(size=(rows,n));v=r.normal(size=(u,n));dy=r.normal(size=(rows,len(ids)))
            np.testing.assert_allclose(b.forward(a,v,ids),a@v[ids].T,rtol=1e-12,atol=1e-12)
            dx,dw=b.backward(a,v,ids,dy);g=np.zeros((rows,u))
            for j,i in enumerate(ids):g[:,i]+=dy[:,j]
            np.testing.assert_allclose(dx,dy@v[ids],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(dw,g.T@a,rtol=1e-12,atol=1e-12)
        with self.assertRaises(ValueError):Int4Projection(1,2,1,b'\xff',b'\0'*8)
        with self.assertRaises(ValueError):b.forward(a,v,np.array([999],dtype=np.uint32))
    def test_optional_torch_autograd(self):
        try:import torch
        except ImportError:self.skipTest('optional torch')
        b=TiedCPU(os.environ['GTC_NATIVE_LIBRARY']);torch.manual_seed(631)
        a=torch.randn(7,9,dtype=torch.float64,requires_grad=True);w=torch.randn(3,9,dtype=torch.float64,requires_grad=True);ids=torch.arange(12)%3
        y=tied_linear_torch(a,w,ids,backend=b);ref=torch.nn.functional.linear(a,w.index_select(0,ids))
        torch.testing.assert_close(y,ref)
        dy=torch.randn_like(y)
        for g,h in zip(torch.autograd.grad(y,(a,w),dy),torch.autograd.grad(ref,(a,w),dy)):torch.testing.assert_close(g,h)
