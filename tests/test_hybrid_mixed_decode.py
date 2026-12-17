import os,unittest
try:
    import torch
except ImportError:
    torch=None
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.mixed_decode import NativeMixedDecode

@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'optional torch/native')
class MixedDecodeTests(unittest.TestCase):
    def test_packed_rows(self):
        old=torch.get_num_threads();torch.set_num_threads(1);self.addCleanup(torch.set_num_threads,old)
        prec=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,prec)
        torch.manual_seed(2026)
        for n,o in ((1,9),(3,7),(15,19),(31,17),(64,64),(127,65),(768,128)):
            w=torch.randint(-7,8,(o,n)).float()/8
            a,b=torch.randn(8,n),torch.randn(9,n)
            p=MixedLinear(w,a,b,atol=.001,rtol=.001)
            native=NativeMixedDecode(p,os.environ['GTC_NATIVE_LIBRARY'])
            for _ in range(10):
                x=torch.randn(1,n)
                torch.testing.assert_close(native.apply(x),p.apply(x),rtol=3e-4,atol=2e-4)
            x=torch.randn(3,n)
            torch.testing.assert_close(native.apply(x),p.apply(x),rtol=0,atol=0)
        # Loose INT4 admission and strict FP32 fallback tested separately.
        n=129;o=64;w=torch.randn(o,n);a,b=torch.randn(8,n),torch.randn(9,n)
        p=MixedLinear(w,a,b,atol=.12,rtol=.02)
        native=NativeMixedDecode(p,os.environ['GTC_NATIVE_LIBRARY'])
        for _ in range(10):
            x=torch.randn(1,n);torch.testing.assert_close(native.apply(x),p.apply(x),rtol=3e-4,atol=2e-4)
        x=torch.randn(3,n);torch.testing.assert_close(native.apply(x),p.apply(x),rtol=0,atol=0)
