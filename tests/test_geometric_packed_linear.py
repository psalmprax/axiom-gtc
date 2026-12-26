import unittest
try:import torch
except ImportError:torch=None

@unittest.skipUnless(torch is not None,"optional PyTorch dependency")
class PackedGeometryTests(unittest.TestCase):
    def test_exact_basis_and_packing(self):
        from axiom_gtc.geometric_packed_linear import GeometricPackedLinear,basis_transform,inverse_basis_transform,_signs
        torch.manual_seed(331)
        for n in (8,23,32,64):
            x=torch.randn(5,n);w=torch.randn(13,n);s=_signs(n,41,w.device,w.dtype)
            torch.testing.assert_close(inverse_basis_transform(basis_transform(x,s),s),x,rtol=0,atol=1e-6)
            torch.testing.assert_close(basis_transform(x,s)@basis_transform(w,s).T,x@w.T,rtol=1e-6,atol=1e-5)
            layer=torch.nn.Linear(n,13)
            for bits in (2,4,8):
                for rotation in (False,True):
                    m=GeometricPackedLinear(layer,bits=bits,group_size=16,rotation=rotation,seed=41)
                    self.assertEqual(m.packed.numel(),(13*n*bits+7)//8)
                    torch.testing.assert_close(m(x),torch.nn.functional.linear(x,m.materialized_weight(),m.bias),atol=2e-6,rtol=1e-5)
                    self.assertGreater(layer.weight.numel()*4,m.stored_weight_bytes)
                    if bits<8:self.assertLess(m.packed.numel(),layer.weight.numel())

    def test_model_roundtrip(self):
        from axiom_gtc.geometric_packed_linear import pack_model,payload_bytes,selected_linears
        from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
        torch.manual_seed(332)
        m=HybridQuantumTransformer("classical").eval();config={n:{"bits":4,"group_size":16,"rotation":True,"seed":i} for i,n in enumerate(selected_linears(m))}
        packed=pack_model(m,config);materialized=pack_model(m,config,materialized=True)
        tok=torch.randint(27,(3,24))
        torch.testing.assert_close(packed(tok),materialized(tok),atol=2e-6,rtol=1e-5)
        self.assertLess(payload_bytes(packed),payload_bytes(m))
        other=pack_model(HybridQuantumTransformer("classical"),config);other.load_state_dict(packed.state_dict())
        torch.testing.assert_close(other(tok),packed(tok),rtol=0,atol=0)
