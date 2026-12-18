import os,unittest
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class RouterTests(unittest.TestCase):
    def test_route(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.kernel_router import KernelRouter
        old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,old)
        torch.manual_seed(42);w=torch.randint(-7,8,(64,128)).float()/64;a,b=torch.randn(8,128),torch.randn(8,128)
        p=MixedLinear(w,a,b,atol=.001,rtol=.001);r=KernelRouter(p,os.environ['GTC_NATIVE_LIBRARY'],a,b,atol=.02,rtol=.02,repeats=5)
        self.assertIn(r.selected,('prefill','tiled','residual','amx','prefill_fallback'))
        torch.testing.assert_close(r.apply(b),p.apply(b),atol=.02,rtol=.02)
        torch.testing.assert_close(r.apply(b[:3]),p.apply(b[:3]),atol=2e-4,rtol=3e-4)
