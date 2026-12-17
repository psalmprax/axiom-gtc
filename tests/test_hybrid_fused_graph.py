import os,unittest
try:import torch
except ImportError:torch=None

@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class FusedGraphTests(unittest.TestCase):
    def test_fusion_and_branch(self):
        from axiom_gtc.fused_graph import compile_fused_graph
        torch.manual_seed(17);p=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision('highest');self.addCleanup(torch.set_float32_matmul_precision,p)
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__();self.a=torch.nn.Linear(32,32);self.b=torch.nn.Linear(32,16)
            def forward(self,x):
                y=torch.relu(self.a(x));z=self.b(y);return torch.relu(z)+z
        m=M().eval().requires_grad_(False)
        for l in (m.a,m.b):l.weight.copy_(torch.randint(-7,8,l.weight.shape).float()/8)
        a,b=torch.randn(8,32),torch.randn(9,32)
        g,info=compile_fused_graph(m,{'a':(a,b),'b':(m.a(a).relu(),m.a(b).relu())},os.environ['GTC_NATIVE_LIBRARY'],atol=.001,rtol=.001)
        self.assertEqual(info['fused_relu'],1);self.assertEqual(info['packed_linears'],2)
        x=torch.randn(5,32);torch.testing.assert_close(g(x),m(x),rtol=3e-4,atol=2e-4)
