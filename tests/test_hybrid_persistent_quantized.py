import os,unittest
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class PersistentTests(unittest.TestCase):
    def test_prepack(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.persistent_quantized import PersistentQuantized
        if 'x86' not in torch.backends.quantized.supported_engines:self.skipTest('x86 quantized backend')
        old=torch.backends.quantized.engine;torch.backends.quantized.engine='x86';self.addCleanup(setattr,torch.backends.quantized,'engine',old)
        oldp=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,oldp)
        torch.manual_seed(58);w=torch.randint(-7,8,(64,128)).float()/64;a,b=torch.randn(8,128),torch.randn(9,128);p=MixedLinear(w,a,b,atol=.001,rtol=.001);lib=os.environ['GTC_NATIVE_LIBRARY']
        op=PersistentQuantized(p,lib,a,b,atol=.15,rtol=.05)
        self.assertTrue(op.admitted,op.report())
        torch.testing.assert_close(op.apply(b),p.apply(b),atol=.15,rtol=.05)
        x=torch.randn(16,128);self.assertEqual(op.apply(x).shape,(16,64))
        fallback=PersistentQuantized(p,lib,a,b,max_extra_logical_bytes=0)
        self.assertFalse(fallback.admitted);self.assertEqual(fallback.reason,'memory_budget')
        torch.testing.assert_close(fallback.apply(b),p.apply(b),atol=2e-4,rtol=3e-4)
