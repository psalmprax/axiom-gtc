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

    def test_correlated_calibration(self):
        from axiom_gtc.factor_initialization import covariance_basis,factor_basis,factor_from_basis
        torch.manual_seed(7);m=torch.nn.Linear(32,64).eval().requires_grad_(False)
        x=torch.randn(128,4)@torch.randn(4,32)+.01*torch.randn(128,32)
        g=x.double().T@x.double()/len(x);k=8
        a=factor_from_basis(m,k,factor_basis(m.weight.detach()))
        b=factor_from_basis(m,k,covariance_basis(m.weight.detach(),g))
        ridge=max(float(g.diagonal().mean())*.01,1e-8)
        def loss(z):
            e=(z.up.weight@z.down.weight-m.weight).double()
            return float((e@(g+ridge*torch.eye(32,dtype=torch.float64))*e).sum())
        self.assertLessEqual(loss(b),loss(a)+1e-5)

    def test_sampled_covariance_matches_dense_objective(self):
        from axiom_gtc.factor_initialization import covariance_basis,sampled_covariance_basis,factor_from_basis
        torch.manual_seed(21);m=torch.nn.Linear(32,64).eval().requires_grad_(False)
        x=torch.randn(24,5)@torch.randn(5,32)+.01*torch.randn(24,32)
        g=x.double().T@x.double()/len(x);k=8
        a=factor_from_basis(m,k,covariance_basis(m.weight.detach(),g))
        b=factor_from_basis(m,k,sampled_covariance_basis(m.weight.detach(),x))
        ridge=max(float(g.diagonal().mean())*.01,1e-8)
        def loss(z):
            e=(z.up.weight@z.down.weight-m.weight).double()
            return float((e@(g+ridge*torch.eye(32,dtype=torch.float64))*e).sum())
        self.assertAlmostEqual(loss(b),loss(a),places=4)
