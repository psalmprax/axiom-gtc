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
