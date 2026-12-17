import unittest
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None,'torch optional')
class FactorInitializationTests(unittest.TestCase):
    def test_weighted_loss_and_storage(self):
        from axiom_gtc.factor_initialization import candidate_ranks,factor_basis,factor_from_basis
        torch.manual_seed(4)
        m=torch.nn.Linear(32,64).eval().requires_grad_(False)
        scale=torch.linspace(.1,10,32)
        ranks=candidate_ranks(32,64)
        self.assertTrue(all(k*(32+64)<32*64 for k in ranks))
        k=ranks[-1]
        a=factor_from_basis(m,k,factor_basis(m.weight.detach()))
        b=factor_from_basis(m,k,factor_basis(m.weight.detach(),scale))
        def loss(z):return (((z.up.weight@z.down.weight-m.weight)*scale).square().sum()).item()
        self.assertLessEqual(loss(b),loss(a)+1e-5)
        self.assertTrue(torch.equal(m.bias,b.up.bias))
        self.assertFalse(b.up.bias.requires_grad)
        with self.assertRaises(ValueError):factor_from_basis(m,32,factor_basis(m.weight.detach()))
