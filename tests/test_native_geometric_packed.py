import platform,unittest
try:import torch
except ImportError:torch=None
@unittest.skipUnless(torch is not None and platform.system()=="Linux" and platform.machine()=="x86_64","CPU PyTorch and native artifact")
class NativePackedTests(unittest.TestCase):
    def test_native_packed_exact_reference(self):
        from axiom_gtc.geometric_packed_linear import GeometricPackedLinear
        from axiom_gtc.native_geometric_packed import NativeGeometricPackedLinear
        torch.manual_seed(331)
        with torch.no_grad():
            for n in (8,23,32,64):
                x=torch.randn(11,n)
                for bits in (2,4,8):
                    for rotation in (False,True):
                        q=GeometricPackedLinear(torch.nn.Linear(n,17),bits=bits,rotation=rotation,seed=133)
                        a=NativeGeometricPackedLinear(q)
                        torch.testing.assert_close(a(x),q(x),atol=2e-6,rtol=1e-5)
                        self.assertEqual(a.stored_weight_bytes,q.stored_weight_bytes)
