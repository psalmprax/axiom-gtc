import unittest,copy
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None,'torch optional')
class ModelCertificateTests(unittest.TestCase):
    def test_complete_real_model(self):
        from axiom_gtc.compressed_lm import CompressedLM
        from axiom_gtc.latent_model_certificate import certify_latent_model
        torch.manual_seed(55);a=CompressedLM(16,16,8,2,3,4,16).eval().requires_grad_(False);b=copy.deepcopy(a)
        bound,r=certify_latent_model(a,b);self.assertEqual(bound.error,0);self.assertGreater(r['nodes'],20)
        b.blocks[0].attention.key.weight[0,0]+=.001;b.embedding.weight[0,0]+=.001
        bound,r=certify_latent_model(a,b);self.assertGreater(bound.error,0)
        with torch.no_grad():
            x=torch.randint(0,16,(2,11));err=float((a(x)-b(x)).abs().max())
        self.assertLessEqual(err,float(bound.error))
