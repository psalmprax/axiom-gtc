import os,unittest
try:import torch
except ImportError:torch=None

@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class ResidualTests(unittest.TestCase):
    def test_integer_route_and_fallback(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.residual_int8 import ResidualInt8
        torch.manual_seed(55);old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,old)
        n,o=128,64;w=torch.randint(-7,8,(o,n)).float()/32;w[o//2:]=torch.randint(-127,128,(o//2,n)).float()/512
        a,b=torch.randn(8,n),torch.randn(9,n);p=MixedLinear(w,a,b,atol=.001,rtol=.001);lib=os.environ['GTC_NATIVE_LIBRARY']
        op=ResidualInt8(p,lib,activation_atol=.02,min_rows=1)
        for r in (1,4,16,32):
            x=torch.randn(r,n);y,info=op.apply_with_report(x)
            self.assertEqual(info['route'],'residual_int8')
            torch.testing.assert_close(y,p.apply(x),rtol=0,atol=info['real_residual_bound']+2e-5)
        # Adversarial signed-byte and odd-width cases check the widened AVX2 path.
        for n in (15,16,17,31,129):
            w=torch.randint(-7,8,(64,n)).float()/32;w[32:]=torch.randint(-127,128,(32,n)).float()/512
            a,b=torch.randn(8,n),torch.randn(9,n);p=MixedLinear(w,a,b,atol=.001,rtol=.001)
            native=ResidualInt8(p,lib,activation_atol=.02,min_rows=1)
            for r in (1,3,4,5,16):
                x=torch.randn(r,n);y,info=native.apply_with_report(x)
                self.assertEqual(info['route'],'residual_int8')
                torch.testing.assert_close(y,p.apply(x),rtol=0,atol=info['real_residual_bound']+2e-5)
        strict=ResidualInt8(p,lib,activation_atol=0.,min_rows=1)
        x=torch.randn(8,n);y,info=strict.apply_with_report(x)
        self.assertEqual(info['reason'],'residual_budget')
        torch.testing.assert_close(y,p.apply(x),rtol=3e-4,atol=2e-4)
