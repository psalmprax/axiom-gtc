"""Controls for expanded numerical representation and trained checkpoint replay."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
try:
    import torch
    import numpy as np
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None, "optional CPU PyTorch STEM experiment")
class StemStructuredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_structured_curriculum as s
        cls.s=s;torch.set_num_threads(1)
    def test_group_disjoint_and_frozen_holdouts(self):
        parts=self.s.split_groups()
        for k,g in parts.items():
            for j,h in parts.items():
                if j!=k:self.assertFalse(set(g)&set(h))
        old=self.s.old.data()
        self.assertEqual(set(parts["old_test"]),{r[3] for r in old["test"]})
        self.assertEqual(set(parts["old_ood_pairs"]),{r[3] for r in old["ood"]})
        self.assertTrue({r[3] for r in old["validation"]}<=set(parts["validation"]))
        self.assertTrue(all(max(g)<=32 for g in parts["train"]))
        self.assertTrue(all(min(g)>32 for g in parts["fresh_ood"]))
    def test_alignment_is_lossless_no_answer_in_prompt(self):
        for a,b in [(1,1),(3,7),(24,17),(48,48)]:
            aligned=self.s.encode(a,b,"aligned")
            raw=self.s.encode(a,b,"raw")
            for index,((prompt,answer,f,g),(_,r,ff,gg)) in enumerate(zip(aligned,raw)):
                left=int(prompt[4]+prompt[2]);right=int(prompt[5]+prompt[3])
                self.assertEqual(left,a)
                self.assertEqual(right,a+b if index==6 else b)
                self.assertEqual(int(answer[0]+answer[1:5][::-1]),int(r[:-1]))
                self.assertEqual((f,g),(ff,gg))
    def test_prompt_unique_mask_and_target(self):
        for fmt in ("aligned","raw"):
            parts=self.s.dataset(fmt);prompts=[r[0] for rs in parts.values() for r in rs]
            self.assertEqual(len(prompts),len(set(prompts)))
            x,y=self.s.tensorize(parts["fresh_test"])
            for i,(prompt,answer,*_) in enumerate(parts["fresh_test"]):
                self.assertTrue((y[i,:len(prompt)-1]==-100).all())
                self.assertEqual("".join(self.s.old.VOCAB[k] for k in y[i][y[i]!=-100].tolist()),answer)
    def test_receipt_replay(self):
        import hashlib
        r=json.loads((ROOT/"benchmarks/stem-structured-curriculum-receipt.json").read_text())
        for fmt in ("aligned","raw"):
            self.assertEqual(r["dataset_sha256"][fmt],hashlib.sha256(json.dumps(self.s.dataset(fmt),sort_keys=True).encode()).hexdigest())
        for runs in r["seeds"].values():
            digests={a["batch_sha256"] for key,a in runs.items() if not key.endswith("equal_time")}
            self.assertEqual(len(digests),1)
            for key,run in runs.items():
                mode,fmt=key.split("_")[:2];path=ROOT/run["checkpoint"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),run["sha256"])
                m=self.s.sparse_quantum_transformer(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                got=self.s.evaluate(m,self.s.dataset(fmt)["fresh_test"],True)
                self.assertEqual(got["family_exact"],run["metrics"]["fresh_test"]["family_exact"])
                self.assertAlmostEqual(got["answer_token_nll"],run["metrics"]["fresh_test"]["answer_token_nll"],places=6)

    def test_encoded_receipt(self):
        import hashlib
        r=json.loads((ROOT/"benchmarks/stem-structured-encoded-replay-receipt.json").read_text())
        self.assertEqual(hashlib.sha256((ROOT/r["checkpoint_path"]).read_bytes()).hexdigest(),r["checkpoint_sha256"])
        self.assertEqual(r["target_mask"],"619317511169")
        self.assertEqual(r["targets"],48)
        for key,panel in r["panels"].items():
            self.assertEqual(panel["matched_answer_token_argmaxes"],r["targets"])
            self.assertLess(panel["max_logit_error"],2e-5)
            self.assertEqual(panel["ideal_recovery_rounds"],0 if key=="0" else panel["circuit_calls"]*panel["abstract_gates_each"])
