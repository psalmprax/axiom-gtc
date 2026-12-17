import os,unittest
import numpy as np
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_NATIVE_LIBRARY'),'native torch optional')
class NativeLatentTests(unittest.TestCase):
    def test_prefill_decode(self):
        from axiom_gtc.compressed_lm import CompressedLM
        from axiom_gtc.native_latent_lm import NativeLatentLM
        torch.manual_seed(77)
        model=CompressedLM(47,64,16,2,5,7,32).eval().requires_grad_(False)
        ids=np.arange(19,dtype=np.int64)%47
        op=NativeLatentLM(model,os.environ['GTC_NATIVE_LIBRARY']);self.addCleanup(op.close)
        with torch.no_grad():ref=model(torch.from_numpy(ids)[None])[0].numpy()
        np.testing.assert_allclose(op.run(ids),ref,atol=2e-5,rtol=2e-5)
        op.reset();a=op.run(ids[:8]);b=np.concatenate([op.run(ids[i:i+1]) for i in range(8,19)])
        np.testing.assert_allclose(np.concatenate((a,b)),ref,atol=2e-5,rtol=2e-5)
        op.reset();np.testing.assert_allclose(op.run(ids,last_only=True),ref[-1:],atol=2e-5,rtol=2e-5)
        pos=op.position
        with self.assertRaises(ValueError):op.run(np.array([1,-1],np.int64))
        self.assertEqual(op.position,pos);self.assertEqual(op.cache_bytes,2*2*32*5*4)

    def test_batch_boundary_and_last_only(self):
        from axiom_gtc.compressed_lm import CompressedLM
        from axiom_gtc.native_latent_lm import NativeLatentLM
        torch.manual_seed(92);m=CompressedLM(47,64,16,2,5,7,128).eval().requires_grad_(False)
        ids=np.arange(97,dtype=np.int64)%47;op=NativeLatentLM(m,os.environ['GTC_NATIVE_LIBRARY']);self.addCleanup(op.close)
        with torch.no_grad():ref=m(torch.from_numpy(ids)[None])[0].numpy()
        np.testing.assert_allclose(op.run(ids),ref,atol=5e-5,rtol=5e-5)
        self.assertLess(op.weight_bytes,op.source_weight_bytes)
        op.reset();a=op.run(ids[:65],last_only=True);b=op.run(ids[65:],last_only=True)
        np.testing.assert_allclose(a,ref[64:65],atol=5e-5,rtol=5e-5);np.testing.assert_allclose(b,ref[-1:],atol=5e-5,rtol=5e-5)
