"""Keyword invariance diagnosis, canonical checkpoint and learned rule checks."""
import hashlib
import itertools
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
try:
    import torch
    import numpy as np
    import sympy as sp
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None, "optional CPU PyTorch and SymPy")
class AdvancedCanonicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_advanced_canonical as ca
        import stem_calculus_rewrite as rw
        cls.ca=ca;cls.rw=rw;torch.set_num_threads(1)
    def test_generic_keyword_invariance(self):
        c=self.ca;row=c.c.dataset()["test"][0];p=row[0]
        expected=c.canonical(row)
        for perm in itertools.permutations(p[2:5]):
            alt=(p[:2]+list(perm)+p[5:],*row[1:])
            self.assertEqual(c.canonical(alt),expected)
        data=c.parts()
        self.assertEqual(len(data["train"]),900)
        self.assertEqual(len(data["test"]),360)
        for k,r in data.items():
            for j,s in data.items():
                if j!=k:self.assertFalse({tuple(x[0]) for x in r}&{tuple(x[0]) for x in s})
    def test_diagnostic_and_checkpoint_replay(self):
        ca=self.ca;c=ca.c
        audit=json.loads((ROOT/"benchmarks/stem-advanced-prompt-audit-receipt.json").read_text())
        for arms in audit["seeds"].values():
            for a in arms.values():self.assertEqual(sum(v["correct"] for v in a["reverse_keywords"].values()),360)
        r=json.loads((ROOT/"benchmarks/stem-advanced-canonical-receipt.json").read_text());data=ca.parts()
        self.assertEqual(r["data_sha256"],hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest())
        for arms in r["seeds"].values():
            for mode,a in arms.items():
                path=ROOT/a["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),a["sha256"])
                m=c.PlanTransformer(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                got=c.evaluate(m,data["test"])
                self.assertEqual(got["domains"],a["test"]["domains"]);self.assertEqual(got["tasks"],a["test"]["tasks"])
    def test_calculus_rewrite_no_diff_oracle(self):
        rw=self.rw;r=json.loads((ROOT/"benchmarks/stem-calculus-rewrite-receipt.json").read_text())
        tree=("mul",("sin",("pow",("var","x"),3)),("exp",("mul",("const",2),("var","x"))))
        truth=sp.diff(rw.expr(tree),sp.Symbol("x",real=True))
        for arms in r["seeds"].values():
            for mode,a in arms.items():
                path=ROOT/a["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),a["sha256"])
                m=rw.Model(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                rules=rw.inferred(m)
                self.assertEqual(len(rules),24)
                with patch.object(sp,"diff",side_effect=AssertionError("oracle must not be used by derive")):
                    got=rw.derive(tree,"x",rules)
                self.assertEqual(sp.simplify(got-truth),0)
                self.assertEqual(rw.panel(rules),a["unseen_trees"])

    def test_learned_execution_and_qec_receipts(self):
        r=json.loads((ROOT/"benchmarks/stem-advanced-canonical-execution-receipt.json").read_text())
        self.assertEqual(r["tasks"],30)
        for arms in r["seeds"].values():
            for a in arms.values():
                self.assertEqual(a["exact"],30);self.assertEqual(a["abstained"],0)
        q=json.loads((ROOT/"benchmarks/stem-advanced-qec-receipt.json").read_text())
        self.assertEqual(q["correct_unencoded"],4)
        self.assertEqual(q["target_mask"],"619317511169")
        for a in q["panels"].values():self.assertEqual(a["plans"],q["baseline_plans"])
