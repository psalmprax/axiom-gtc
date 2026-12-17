import os,unittest
try:import torch
except ImportError:torch=None
from fractions import Fraction
from axiom_gtc.sparse_quantum import SparseQuantum

class QuantumTests(unittest.TestCase):
    def test_exact_ghz(self):
        q=SparseQuantum(60,max_support=2).gate('H',0)
        for i in range(1,60):q.gate('CNOT',0,i)
        self.assertEqual(q.probabilities(),{0:Fraction(1,2),(1<<60)-1:Fraction(1,2)})
        self.assertEqual(q.support,2)
        with self.assertRaises(ValueError):q.gate('H',1)
        self.assertEqual(q.support,2)
    def test_interference(self):
        q=SparseQuantum(2).gate('H',0).gate('S',0).gate('S',0).gate('H',0)
        self.assertEqual(q.probabilities(),{1:Fraction(1)})
        q=SparseQuantum(1).gate('H',0).gate('H',0)
        self.assertEqual(q.probabilities(),{0:Fraction(1)})

@unittest.skipIf(torch is None,'optional torch')
class NextTorchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(93);p=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,p)
    def test_tiled(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.packed_tiled import PackedTiled
        lib=os.environ.get('GTC_NATIVE_LIBRARY')
        if not lib:self.skipTest('native library')
        for n,o in ((1,9),(31,19),(128,64),(129,33)):
            w=torch.randint(-7,8,(o,n)).float()/8
            w[o//2:]=torch.randint(-127,128,(o-o//2,n)).float()/128
            a,b=torch.randn(8,n),torch.randn(9,n);p=MixedLinear(w,a,b,atol=.001,rtol=.001);q=PackedTiled(p,lib);bias=torch.randn(o)
            for r in (1,3,4,5,16):
                x=torch.randn(r,n)
                torch.testing.assert_close(q.apply(x,bias=bias,relu=True),(p.apply(x)+bias).relu(),rtol=3e-4,atol=2e-4)
                torch.testing.assert_close(q.apply(x),p.apply(x),rtol=3e-4,atol=2e-4)
    def test_feedback(self):
        from axiom_gtc.route_feedback import calibrate_routes
        a,b=torch.randn(3,5),torch.randn(3,5)
        fn,info=calibrate_routes(lambda x:x*2,{'equivalent':lambda x:x+x,'wrong':lambda x:x+1},a,b)
        self.assertFalse(next(x for x in info['records'] if x.route=='wrong').admitted);torch.testing.assert_close(fn(b),b*2)
    def test_latent(self):
        from axiom_gtc.latent_transformer import LatentAttention,LatentBlock
        a=LatentAttention(32,8).double();x=torch.randn(2,7,32,dtype=torch.float64,requires_grad=True)
        y,z=a(x),a.dense_oracle(x);torch.testing.assert_close(y,z,atol=1e-12,rtol=1e-12)
        pars=(x,*a.parameters());g=torch.autograd.grad(y.square().sum(),pars);h=torch.autograd.grad(z.square().sum(),pars)
        for v,w in zip(g,h):torch.testing.assert_close(v,w,atol=1e-11,rtol=1e-10)
        a.eval()
        with torch.no_grad():
            c=a.cache(2,7);out=torch.cat([c.step(x[:,i:i+1]) for i in range(7)],1)
            torch.testing.assert_close(out,a(x),atol=1e-12,rtol=1e-12);self.assertEqual(c.allocated_bytes,2*2*7*8*8)
        m=LatentBlock(32,8,8);opt=torch.optim.AdamW(m.parameters(),lr=.001);opt.zero_grad();loss=m(torch.randn(2,7,32)).square().mean();loss.backward();opt.step()
        self.assertTrue(torch.isfinite(loss))
