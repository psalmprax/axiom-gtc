import os,unittest
import numpy as np
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None or not os.environ.get('GTC_RUST_LATENT_LIBRARY') or not os.environ.get('GTC_NATIVE_LIBRARY'),'native libraries required')
class RustLatentTests(unittest.TestCase):
    def test_matched_execution(self):
        from axiom_gtc.compressed_lm import CompressedLM
        from axiom_gtc.native_latent_lm import NativeLatentLM
        torch.manual_seed(84);m=CompressedLM(47,64,16,2,5,7,32).eval().requires_grad_(False)
        ids=np.arange(19,dtype=np.int64)%47
        c=NativeLatentLM(m,os.environ['GTC_NATIVE_LIBRARY']);r=NativeLatentLM(m,os.environ['GTC_RUST_LATENT_LIBRARY'])
        self.addCleanup(c.close);self.addCleanup(r.close)
        with torch.no_grad():ref=m(torch.from_numpy(ids)[None])[0].numpy()
        y=np.empty_like(ref);self.assertIs(r.run(ids,out=y),y);np.testing.assert_allclose(y,ref,atol=5e-5,rtol=5e-5)
        np.testing.assert_allclose(c.run(ids),y,atol=5e-5,rtol=5e-5)
        r.reset();r.run(ids[:8]);z=np.concatenate([r.run(ids[i:i+1]) for i in range(8,19)])
        np.testing.assert_allclose(z,ref[8:],atol=5e-5,rtol=5e-5)
        with self.assertRaises(ValueError):r.run(np.array([-1],np.int64))
        self.assertEqual(r.position,19)
