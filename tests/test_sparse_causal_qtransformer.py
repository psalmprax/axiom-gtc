import platform,unittest
try:import torch
except ImportError:torch=None
@unittest.skipUnless(torch is not None and platform.system()=="Linux" and platform.machine()=="x86_64","CPU PyTorch native feature artifact")
class SparseCausalTests(unittest.TestCase):
    def test_prefix_independence_and_gradient(self):
        from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer
        torch.manual_seed(533);torch.set_num_threads(1)
        m=sparse_quantum_transformer("hybrid");tokens=torch.randint(27,(3,24));other=tokens.clone();other[:,13:]=(other[:,13:]+1)%27
        a=m(tokens);b=m(other)
        torch.testing.assert_close(a[:,:13],b[:,:13],rtol=0,atol=2e-6)
        a.square().mean().backward()
        self.assertTrue(torch.isfinite(m.block2.ffn.circuit.theta.grad).all())
        self.assertGreater(float(m.block2.ffn.circuit.theta.grad.abs().max()),0)
        cl=sparse_quantum_transformer("classical")
        self.assertLess(abs(sum(p.numel() for p in m.parameters())-sum(p.numel() for p in cl.parameters())),100)
