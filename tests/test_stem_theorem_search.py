"""Independent constructive proof checking, heldout splits and Lean receipts."""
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
@unittest.skipUnless(torch is not None, "optional CPU PyTorch theorem research")
class StemTheoremTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_theorem_search as t
        import stem_group_formal_rewrite as g
        cls.t=t;cls.g=g;torch.set_num_threads(1)
    def test_independent_proof_checker_and_negative_controls(self):
        t=self.t
        self.assertTrue(t.check(t.I(t.P,t.P),("lam",t.P,("h",0))))
        self.assertFalse(t.check(t.I(t.P,t.Q),("lam",t.P,("h",0))))
        self.assertFalse(t.check(t.P,("h",0)))
        self.assertFalse(t.check(t.I(t.P,t.Q),("lam",t.P,("absurd",t.Q,("h",0)))))
        for f in (t.O(t.P,t.I(t.P,t.FALSE)),t.I(t.I(t.I(t.P,t.Q),t.P),t.P)):
            proof,_,_=t.search(f,2048);self.assertIsNone(proof)
    def test_data_and_replay(self):
        t=self.t;parts=t.dataset();allsets={k:{r[0] for r in v} for k,v in parts.items() if k!="negative"}
        for k,r in allsets.items():
            for j,s in allsets.items():
                if j!=k:self.assertFalse(r&s)
        for k in ("train","validation","test"):
            self.assertTrue(all(t.check(f,p) for f,_,p,_ in parts[k]))
        self.assertTrue(all(t.search(f,128)[0] is None for f in parts["negative"]))
        receipt=json.loads((ROOT/"benchmarks/stem-theorem-search-receipt.json").read_text())
        self.assertEqual(receipt["data_sha256"],hashlib.sha256(json.dumps(parts).encode()).hexdigest())
        for arms in receipt["seeds"].values():
            for mode,a in arms.items():
                path=ROOT/a["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),a["sha256"])
                m=t.Ranker(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                got,_=t.evaluate(m,parts)
                for k in ("heldout","negative"):
                    self.assertEqual(got[k]["proved"],a["search"][k]["proved"]);self.assertEqual(got[k]["nodes"],a["search"][k]["nodes"])
    def test_lean_receipt(self):
        r=json.loads((ROOT/"benchmarks/stem-lean-theorem-verification-receipt.json").read_text())
        self.assertEqual(sum(v["declarations"] for v in r["files"].values()),1308)
        for path,v in r["files"].items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),v["sha256"])
            self.assertEqual(v["axiom_free"],v["declarations"]);self.assertEqual(v["exit_code"],0)
        self.assertTrue(all(v["rejected"] for v in r["negative_controls"].values()))
    def test_group_rewrite_normalization(self):
        g=self.g
        for size,a,b in g.cases():
            u,proof,n,_=g.normalize(a);v,q,m,_=g.normalize(b)
            self.assertEqual(g.reduced_word(a),g.reduced_word(b));self.assertEqual(u,v)
        r=json.loads((ROOT/"benchmarks/stem-group-formal-rewrite-receipt.json").read_text())
        self.assertEqual(r["theorems"],96);self.assertEqual(hashlib.sha256((ROOT/"benchmarks/stem-group-formal-proofs.lean").read_bytes()).hexdigest(),r["lean_sha256"])
    def test_adaptive_receipt(self):
        r=json.loads((ROOT/"benchmarks/stem-theorem-adaptive-receipt.json").read_text())
        self.assertEqual(r["results"]["heldout"]["proved"],132);self.assertEqual(r["results"]["negative"]["proved"],0)

    def test_group_and_bridge_lean_audit(self):
        r=json.loads((ROOT/"benchmarks/stem-lean-group-audit-receipt.json").read_text())
        self.assertEqual(r["group_declarations"],96);self.assertEqual(r["group_axiom_free"],96)
        self.assertTrue(r["group_all_exit_zero"])
        self.assertEqual(hashlib.sha256((ROOT/"benchmarks/stem-group-formal-proofs.lean").read_bytes()).hexdigest(),r["group_source_sha256"])
        for path,v in r["bridges"]["files"].items():
            self.assertEqual(v["axiom_free"],6);self.assertEqual(v["exit_code"],0)
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),v["sha256"])
    def test_qec_receipt(self):
        r=json.loads((ROOT/"benchmarks/stem-theorem-qec-receipt.json").read_text())
        for v in r["panels"].values():self.assertEqual(v["matched_action_argmaxes"],8);self.assertLess(v["max_logit_error"],2e-5)
