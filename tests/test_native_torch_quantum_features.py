import platform,unittest
try:import torch
except ImportError:torch=None

@unittest.skipUnless(torch is not None and platform.system()=="Linux" and platform.machine()=="x86_64","optional CPU PyTorch and native artifact")
class NativeTorchTests(unittest.TestCase):
    def test_feature_input_theta_and_model_weight_gradients(self):
        from axiom_gtc.hybrid_quantum_transformer import TorchQuantumFeatures,HybridQuantumTransformer
        from axiom_gtc.native_torch_quantum_features import NativeTorchQuantumFeatures,use_native_feature_backend
        torch.manual_seed(531);torch.set_num_threads(1)
        ref=TorchQuantumFeatures().double();native=NativeTorchQuantumFeatures().double();native.load_state_dict(ref.state_dict())
        x=torch.randn(17,8,dtype=torch.float64,requires_grad=True);y=x.detach().clone().requires_grad_();u=torch.randn(17,23,dtype=torch.float64)
        a=ref(x);b=native(y);torch.testing.assert_close(a,b,rtol=0,atol=2e-14)
        (a*u).sum().backward();(b*u).sum().backward()
        torch.testing.assert_close(x.grad,y.grad,rtol=1e-12,atol=1e-12);torch.testing.assert_close(ref.theta.grad,native.theta.grad,rtol=1e-12,atol=1e-12)
        a=HybridQuantumTransformer('hybrid').double();b=HybridQuantumTransformer('hybrid').double();b.load_state_dict(a.state_dict());use_native_feature_backend(b)
        tokens=torch.randint(27,(2,24));target=torch.randint(27,(2,24))
        ya,yb=a(tokens),b(tokens)
        torch.testing.assert_close(ya,yb,rtol=0,atol=1e-11)
        torch.nn.functional.cross_entropy(ya.reshape(-1,27),target.reshape(-1)).backward()
        torch.nn.functional.cross_entropy(yb.reshape(-1,27),target.reshape(-1)).backward()
        for (na,pa),(nb,pb) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(na,nb);torch.testing.assert_close(pa.grad,pb.grad,rtol=1e-10,atol=1e-12)
