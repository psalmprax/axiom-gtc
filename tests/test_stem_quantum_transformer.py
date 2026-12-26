"""Leakage, causal target, symbolic oracle, and saved model replay controls."""
import importlib.util
import json
from pathlib import Path
import unittest
try:
    import torch
    import numpy as np
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None, "optional CPU PyTorch STEM experiment")
class StemQuantumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location("stem_experiment",ROOT/"benchmarks/stem_quantum_transformer.py")
        cls.stem=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.stem)
        torch.set_num_threads(1)
    def test_group_disjoint_and_unique(self):
        parts=self.stem.data()
        groups={k:{row[3] for row in rows} for k,rows in parts.items()}
        for k,g in groups.items():
            for j,h in groups.items():
                if j!=k:self.assertFalse(g&h)
        prompts=[r[0] for rows in parts.values() for r in rows]
        self.assertEqual(len(prompts),len(set(prompts)))
        self.assertEqual(parts,self.stem.data())
    def test_truth_and_supervision(self):
        s=self.stem
        for a,b in ((1,1),(3,7),(24,17)):
            expected=[a+b,a-b,a*b,a%b,a^b,2*(a+b),b]
            self.assertEqual([x[1] for x in s.examples(a,b)],expected)
        rows=s.data()["test"];x,y=s.tensorize(rows)
        for i,(prompt,answer,*_) in enumerate(rows):
            self.assertTrue((y[i,:len(prompt)-1]==-100).all())
            self.assertEqual("".join(s.VOCAB[k] for k in y[i][y[i]!=-100].tolist()),answer)
            self.assertEqual("".join(s.VOCAB[k] for k in x[i,:len(prompt)].tolist()),prompt)
    def test_receipt_replay(self):
        s=self.stem;receipt=json.loads((ROOT/"benchmarks/stem-quantum-transformer-receipt.json").read_text())
        import hashlib
        self.assertEqual(receipt["data_sha256"],hashlib.sha256(json.dumps(s.data(),sort_keys=True).encode()).hexdigest())
        for results in receipt["seeds"].values():
            for key,mode in (("hybrid","hybrid"),("classical","classical"),("classical_equal_time","classical")):
                run=results[key];path=ROOT/run["checkpoint"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),run["sha256"])
                model=s.sparse_quantum_transformer(mode)
                with np.load(path) as arrays:model.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                got=s.evaluate(model,s.data()["test"],True)
                self.assertEqual(got["exact"],run["metrics"]["test"]["exact"])
                self.assertAlmostEqual(got["answer_token_nll"],run["metrics"]["test"]["answer_token_nll"],places=6)
                self.assertEqual(got["family_exact"],run["metrics"]["test"]["family_exact"])
