import os,tempfile,unittest
try:import torch
except ImportError:torch=None

@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class ShardedTests(unittest.TestCase):
    def test_roundtrip(self):
        try:import safetensors
        except ImportError:self.skipTest('safetensors optional')
        from axiom_gtc.sharded_bundle import export_sharded,restore_sharded
        torch.manual_seed(77);old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,old)
        def factory(device):return torch.nn.Sequential(torch.nn.Linear(31,64,device=device),torch.nn.ReLU(),torch.nn.Linear(64,17,device=device))
        m=factory('cpu').eval().requires_grad_(False)
        for l in (m[0],m[2]):l.weight.copy_(torch.randint(-7,8,l.weight.shape).float()/8)
        a,b=torch.randn(8,31),torch.randn(9,31);x=torch.randn(12,31)
        with tempfile.TemporaryDirectory() as d:
            root=d+'/bundle';info=export_sharded(m,{'0':(a,b),'2':(m[:2](a),m[:2](b))},root,atol=.001,rtol=.001)
            g=restore_sharded(lambda:factory('meta'),root,os.environ['GTC_NATIVE_LIBRARY'])
            self.assertEqual(info['linears'],2);self.assertLess(info['selected_payload_bytes'],info['selected_dense_bytes'])
            self.assertEqual(list(g.parameters()),[])
            torch.testing.assert_close(g(x),m(x),rtol=3e-4,atol=2e-4)
            self.assertIs(g[0].ops[0]._workspace,g[2].ops[0]._workspace)
            h=restore_sharded(lambda:factory('meta'),root,os.environ['GTC_NATIVE_LIBRARY'],kernel='int8')
            torch.testing.assert_close(h(x),g(x),rtol=.003,atol=.02)
            self.assertTrue(h[0].route_counts)
