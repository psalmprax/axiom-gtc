"""Finite proof-certificate checkers, malformed controls, and checkpoint replay."""
import hashlib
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
@unittest.skipUnless(torch is not None, "optional CPU PyTorch proof experiment")
class StemProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_proof_domains as p
        import stem_proof_repair as r
        cls.p=p;cls.r=r;torch.set_num_threads(1)
    def test_exact_certificates_and_rejections(self):
        p=self.p
        self.assertTrue(p.group_verify(p.cyclic(6),["group_yes","v0","EOS"]))
        self.assertFalse(p.group_verify(p.cyclic(6),["group_yes","v1","EOS"]))
        self.assertFalse(p.group_verify(p.cyclic(6),["assoc_fail","v0","v1","v2","EOS"]))
        self.assertTrue(p.topo_verify((0,1,2,15),["union_fail","v1","v2","EOS"]))
        self.assertFalse(p.topo_verify((0,1,2,15),["topology_yes","EOS"]))
        self.assertFalse(p.topo_verify((0,15),["union_fail","v0","v15","EOS"]))
        self.assertTrue(p.logic_verify(("x","x","not","or"),["tautology","EOS"]))
        self.assertFalse(p.logic_verify(("x","x","not","or"),["contradiction","EOS"]))
        self.assertTrue(p.logic_verify(("x",),["contingent","v1","v0","EOS"]))
        self.assertFalse(p.logic_verify(("x",),["contingent","v0","v1","EOS"]))
        self.assertFalse(p.logic_verify(("x","y"),["tautology","EOS"]))
        for f in p.RULE:
            self.assertTrue(p.analysis_verify((f,2,0,1,3),p.analysis_label(f)))
            self.assertFalse(p.analysis_verify((f,2,0,1,3),[p.RULE[f],"one","EOS"]))
        self.assertTrue(p.norm_verify((1,-4,2,0),["norm_bound","v4","EOS"]))
        self.assertFalse(p.norm_verify((1,-4,2,0),["norm_bound","v3","EOS"]))
    def test_splits_all_certificates_and_fallback(self):
        p=self.p;parts=p.dataset()
        for k,r in parts.items():
            prompts={tuple(x[0]) for x in r};self.assertEqual(len(prompts),len(r))
            for j,s in parts.items():
                if j!=k:self.assertFalse(prompts&{tuple(x[0]) for x in s})
            for row in r:
                self.assertTrue(p.verify(row,row[1]))
                got,_=self.r.search(row,["not-a-certificate","EOS"])
                self.assertTrue(p.verify(row,got))
    def test_checkpoint_replay(self):
        p=self.p;r=json.loads((ROOT/"benchmarks/stem-proof-domains-receipt.json").read_text());parts=p.dataset()
        self.assertEqual(r["data_sha256"],hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest())
        for arms in r["seeds"].values():
            for mode,a in arms.items():
                path=ROOT/a["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),a["sha256"])
                m=p.Model(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                got=p.evaluate(m,parts["test"])
                self.assertEqual(got["domains"],a["test"]["domains"])
    def test_repair_receipt(self):
        r=json.loads((ROOT/"benchmarks/stem-proof-repair-receipt.json").read_text())
        for arms in r["seeds"].values():
            for a in arms.values():
                for v in a["domains"].values():self.assertEqual(v["repaired_verified"],v["cases"])
