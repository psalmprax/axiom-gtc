import os,unittest
try:
    import numpy as np,torch
except ImportError:torch=None
from axiom_gtc.structure_search import discover_kron,KronCertificate,KronProjection,BlockProjection,StructureProjection
from axiom_gtc.causal_cache import CausalKeyCache,native_causal_groups
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.whole_graph import compile_shared_graph
from axiom_gtc.hierarchical_training import kron_linear
from axiom_gtc.native_graph import NativeInt4Graph
from axiom_gtc.neural_parity import Packed4,CompiledInt4Graph
from axiom_gtc.neural_backend import pack_int4

@unittest.skipIf(torch is None,'optional torch')
class H25Tests(unittest.TestCase):
    def setUp(self):
        n=torch.get_num_threads();torch.set_num_threads(1);self.addCleanup(torch.set_num_threads,n);torch.manual_seed(631);self.r=np.random.default_rng(631)
    def test_kron(self):
        for a,b,c,d in ((2,3,5,7),(4,4,8,8),(8,16,16,8),(16,8,32,16)):
            for i in range(5):
                w=np.kron(self.r.integers(-2,3,(a,b),dtype=np.int8),self.r.integers(-2,3,(c,d),dtype=np.int8));p=KronProjection(torch.from_numpy(w));self.assertTrue(p.certificate.verify(w))
                for z in (-128,0,127):
                    x=torch.randint(-128,128,(2,3,b*d),dtype=torch.int8);torch.testing.assert_close(p.apply(x,zero_point=z),(x.long()-z)@torch.from_numpy(w).long().T,rtol=0,atol=0)
                cert=p.certificate;bad=KronCertificate(cert.shape,(cert.left[0]+1,*cert.left[1:]),cert.right);self.assertFalse(bad.verify(w))
        self.assertIsNone(discover_kron(self.r.integers(-8,8,(64,64),dtype=np.int8)))
        with torch.autocast('cpu',dtype=torch.bfloat16):torch.testing.assert_close(p.apply(x,zero_point=z),(x.long()-z)@torch.from_numpy(w).long().T,rtol=0,atol=0)
        portfolio=StructureProjection(torch.from_numpy(w));self.assertLess(portfolio.storage_bytes,w.size);torch.testing.assert_close(portfolio.apply(x,zero_point=z),(x.long()-z)@torch.from_numpy(w).long().T,rtol=0,atol=0)
    def test_blocks(self):
        w=np.concatenate([self.r.integers(0,2,(64,3),dtype=np.int8)@self.r.integers(-1,2,(3,256),dtype=np.int8),self.r.integers(-8,8,(64,256),dtype=np.int8)])
        p=BlockProjection(torch.from_numpy(w));self.assertEqual(p.factored,1)
        for z in (-128,0,127):
            x=torch.randint(-128,128,(7,256),dtype=torch.int8);torch.testing.assert_close(p.apply(x,zero_point=z),(x.long()-z)@torch.from_numpy(w).long().T,rtol=0,atol=0)
    def test_cache(self):
        for u in (1,4,31):
            keys=torch.randn(u,7,dtype=torch.float64)[torch.arange(31)%u];q=torch.randn(31,7,dtype=torch.float64);v=torch.randn(31,5,dtype=torch.float64);cache=CausalKeyCache(7,5,max_tokens=31)
            ref=torch.nn.functional.scaled_dot_product_attention(q[None,None],keys[None,None],v[None,None],is_causal=True)[0,0]
            for i in range(31):torch.testing.assert_close(cache.step(q[i],keys[i],v[i]),ref[i],atol=1e-12,rtol=1e-12)
            self.assertEqual(cache.used,u)
            lib=os.environ.get('GTC_NATIVE_LIBRARY')
            if lib:
                y,count=native_causal_groups(lib,q,keys,v);self.assertEqual(count,u);torch.testing.assert_close(y,ref,atol=1e-12,rtol=1e-12)
            with self.assertRaises(ValueError):cache.step(q[0],keys[0],v[0])
    def test_precision(self):
        w=torch.randn(64,128);w[:16]=torch.randint(-7,8,(16,128)).float()/8
        a,b,c=[torch.randn(32,128) for _ in range(3)];p=MixedLinear(w,a,b,atol=.05,rtol=.02)
        self.assertGreaterEqual(p.counts.get(4,0),16)
        for x in (a,b):torch.testing.assert_close(p.apply(x),x@w.T,atol=.0501,rtol=.0201)
        self.assertTrue(torch.isfinite(p.apply(c)).all())
    def test_graph(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__();self.a=torch.nn.Linear(32,64,dtype=torch.float64);self.b=torch.nn.Linear(32,64,dtype=torch.float64);self.b.load_state_dict(self.a.state_dict())
            def forward(self,x):return torch.relu(self.a(x)+self.b(x))+self.a(x)
        m=M().eval().requires_grad_(False);g,report=compile_shared_graph(m);self.assertEqual(report['elided_linears'],2);x=torch.randn(5,32,dtype=torch.float64,requires_grad=True);a,b=g(x),m(x);torch.testing.assert_close(a,b);torch.testing.assert_close(torch.autograd.grad(a.sum(),x)[0],torch.autograd.grad(b.sum(),x)[0]);self.assertEqual(len(list(g.parameters())),2)
    def test_training(self):
        a,b,x=[torch.randn(*s,dtype=torch.float64,requires_grad=True) for s in ((4,3),(5,7),(8,21))];y=kron_linear(x,a,b);ref=x@torch.kron(a,b).T;torch.testing.assert_close(y,ref)
        for g,h in zip(torch.autograd.grad(y.square().sum(),(x,a,b)),torch.autograd.grad(ref.square().sum(),(x,a,b))):torch.testing.assert_close(g,h)
        opt=torch.optim.SGD((a,b),lr=.001);old=a.detach().clone();opt.zero_grad();kron_linear(x.detach(),a,b).square().mean().backward();opt.step();self.assertFalse(torch.equal(a,old))
    def test_native_graph(self):
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        if not lib:self.skipTest('native library missing')
        from contextlib import ExitStack
        with ExitStack() as stack:
            layers=[]
            for n,o in ((31,65),(65,17),(17,31)):
                w=self.r.integers(-8,8,(o,n),dtype=np.int8);p=stack.enter_context(Packed4(lib,pack_int4(w),n));layers.append((p,self.r.integers(-200,200,o,dtype=np.int32),5,0,0,True))
            native=NativeInt4Graph(layers);ref=CompiledInt4Graph(layers)
            for rows in (1,7,32,65):
                x=self.r.integers(-128,128,(rows,31),dtype=np.int8);np.testing.assert_array_equal(native.apply(x),ref.apply(x))
        with self.assertRaises(ValueError):native.apply(x)
