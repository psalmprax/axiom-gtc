import os,tempfile,unittest
try:
    import torch
    import safetensors
except ImportError:torch=None

@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'optional torch/safetensors/native')
class BundleTests(unittest.TestCase):
    def test_restore_meta_model(self):
        from axiom_gtc.mixed_precision import MixedLinear
        from axiom_gtc.model_bundle import save_bundle,load_bundle
        torch.manual_seed(28)
        precision=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,precision)
        def factory(device):
            return torch.nn.Sequential(torch.nn.Linear(32,64,device=device),torch.nn.ReLU(),torch.nn.Linear(64,16,device=device))
        model=factory('cpu').eval().requires_grad_(False)
        for l in (model[0],model[2]):l.weight.copy_(torch.randint(-7,8,l.weight.shape).float()/8)
        x=torch.randn(8,32);a,b=torch.randn(8,32),torch.randn(9,32)
        plans={'0':MixedLinear(model[0].weight,a,b,atol=.001,rtol=.001),'2':MixedLinear(model[2].weight,model[:2](a),model[:2](b),atol=.001,rtol=.001)}
        with tempfile.TemporaryDirectory() as d:
            path=d+'/bundle';save_bundle(model,plans,path)
            restored=load_bundle(lambda:factory('meta'),path,os.environ['GTC_NATIVE_LIBRARY'])
            self.assertEqual(list(restored.parameters()),[])
            torch.testing.assert_close(restored(x),model(x),rtol=3e-4,atol=2e-4)
            with self.assertRaises(ValueError):load_bundle(lambda:factory('cpu'),path,os.environ['GTC_NATIVE_LIBRARY'])
