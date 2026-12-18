import unittest
import numpy as np
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None,'torch optional')
class AdaptiveFactorTests(unittest.TestCase):
    def test_rank_admission(self):
        from axiom_gtc.adaptive_factor_training import AdaptiveLinear,admit_rank,grouped_dictionary
        torch.manual_seed(77);m=AdaptiveLinear(16,12,4).double()
        with torch.no_grad():m.left[:,2:]=0
        a,b=torch.randn(8,16,dtype=torch.float64),torch.randn(9,16,dtype=torch.float64)
        p,r=admit_rank(m,(a,m(a).detach()),(b,m(b).detach()),(1,2,4),max_delta=1e-18)
        self.assertEqual(r['rank'],2);self.assertTrue(r['optimizer_reset_required'])
        torch.testing.assert_close(p(b),m(b))
        opt=torch.optim.AdamW(p.parameters(),lr=.01);loss=p(b).square().mean();loss.backward();opt.step()
        rng=np.random.default_rng(42);basis=rng.normal(size=(2,16));weights=[rng.normal(size=(16,2))@basis for _ in range(3)]
        plan,names=grouped_dictionary({'a':(weights[0],),'b':tuple(weights[1:])},max_rank=4,max_error=1e-10)
        self.assertEqual(names,(('a',0),('b',0),('b',1)));self.assertLess(plan.bytes,sum(x.nbytes for x in weights))
