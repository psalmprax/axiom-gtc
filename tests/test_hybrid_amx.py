import os,unittest,ctypes
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class AMXTests(unittest.TestCase):
    def test_amx_capability_and_tail(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.residual_int8 import ResidualInt8
        torch.manual_seed(62);old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,old)
        lib=os.environ['GTC_NATIVE_LIBRARY']
        for n,o in ((65,19),(128,32),(129,33)):
            w=torch.randint(-7,8,(o,n)).float()/32;w[o//2:]=torch.randint(-127,128,(o-o//2,n)).float()/512
            a,b=torch.randn(8,n),torch.randn(9,n);p=MixedLinear(w,a,b,atol=.001,rtol=.001)
            native=ResidualInt8(p,lib,activation_atol=.02,min_rows=1);amx=ResidualInt8(p,lib,activation_atol=.02,min_rows=1,backend='amx')
            for rows in (1,15,16,17):
                x=torch.randn(rows,n);y,info=amx.apply_with_report(x)
                if amx._amx():
                    self.assertEqual(info['isa'],'amx_int8');torch.testing.assert_close(y,native.apply(x),atol=2e-5,rtol=2e-5)
                else:
                    self.assertEqual(info['reason'],'amx_unavailable');torch.testing.assert_close(y,p.apply(x),atol=2e-4,rtol=3e-4)
