"""Focused controls for the offline research adapter."""
import sys
import unittest
from pathlib import Path
import numpy as np
# These archived experiments depend on the optional CPU PyTorch ranker stack.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional CPU PyTorch required for archived STEM research tests") from exc

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
import stem_bounded_weight_repair as r

class BoundedRepairTests(unittest.TestCase):
    def test_patch_preserves_original_and_all_other_parameters(self):
        for mode in ("hybrid","classical"):
            model,_=r.load(mode,261264)
            snapshot={k:v.clone() for k,v in model.state_dict().items()}
            d=r.project(np.random.default_rng(16).normal(size=(8,32)),2)
            repaired=r.patched(model,d,.10)
            for k,v in repaired.state_dict().items():
                self.assertTrue(torch.equal(model.state_dict()[k],snapshot[k]))
                if k!=r.LAYER:self.assertTrue(torch.equal(v,snapshot[k]))
                else:
                    actual=(v-snapshot[k]).numpy()
                    self.assertLessEqual(np.linalg.matrix_rank(actual,tol=1e-6),2)
                    self.assertAlmostEqual(float(np.linalg.norm(actual)/np.linalg.norm(snapshot[k].numpy())),.1,places=6)
    def test_reject_invalid_patches(self):
        model,_=r.load("classical",261264)
        for d,scale in ((np.full((8,32),np.nan),.1),(np.ones((8,32)),.1),(np.eye(8,32)/np.sqrt(8),.1),(r.project(np.ones((8,32)),1),1.0)):
            with self.assertRaises(ValueError):r.patched(model,d,scale)
    def test_preservation_gate_detects_offsetting_forgetting(self):
        base={"solved":[True,False],"proved":1,"nodes":40}
        candidate={"solved":[False,True],"proved":1,"nodes":4}
        self.assertEqual(r.changes(base,candidate),{"repaired":1,"forgotten":1})
        self.assertIsNone(r.quality(candidate,base,base,base,.01))
    def test_no_forgetting_and_better_score(self):
        base={"solved":[True,False],"proved":1,"nodes":40}
        candidate={"solved":[True,True],"proved":2,"nodes":20}
        self.assertGreater(r.quality(candidate,base,base,base,.01),r.quality(base,base,base,base,.01))
    def test_native_edited_checkpoint_matches_torch(self):
        rng=np.random.default_rng(55);x=rng.uniform(-1,1,(64,59)).astype(np.float32)
        for mode in ("hybrid","classical"):
            base,_=r.load(mode,261264);model=r.patched(base,r.project(rng.normal(size=(8,32)),1),.1)
            with torch.no_grad():expected=model(torch.from_numpy(x)).numpy()
            actual=r.n.NativeRanker(model,mode)(x)
            np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=1e-5)
if __name__=="__main__":unittest.main()
