"""Exact grammar equivalence, split integrity, verifier and checkpoint replay."""
import hashlib
import itertools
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
@unittest.skipUnless(torch is not None, "optional CPU PyTorch equation research")
class StemEquationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_equation_discovery as s
        cls.s=s;torch.set_num_threads(1)
    def test_exact_polynomial_quotient(self):
        s=self.s;keys=set()
        inputs=list(s.POINTS)+[(-11,3,7),(27,-16,10),(-1,-2,-3)]
        for i,shape,o,p in itertools.product(range(6),"am",s.OPS,s.OPS):
            code=f"{i}{shape}{o}{p}";q=s.polynomial(code);keys.add(q)
            for x in inputs:self.assertEqual(s.direct(code,x),s.poly_value(q,x))
        self.assertEqual(len(keys),26);self.assertEqual(keys,set(s.GRAMMAR.values()))
    def test_split_and_abstention(self):
        s=self.s;p=s.dataset();ps=s.panels()
        for k,rows in p.items():
            prompts={r[0] for r in rows};self.assertEqual(len(prompts),len(rows))
            for j,others in p.items():
                if j!=k:
                    self.assertFalse(prompts&{r[0] for r in others})
                    self.assertFalse(set(ps[k])&set(ps[j]))
            if k!="test":self.assertFalse(any(r[1][:-1] in s.HOLDOUT for r in rows))
        for row in p["test"]:
            _,answer,cat,obs=row
            if cat in ("ambiguous","inconsistent"):
                self.assertIsNone(s.verify(s.CODES[0],obs));self.assertEqual(answer,"?!")
            else:
                self.assertEqual(s.verify(answer[:-1],obs),answer[:-1])
                wrong=next(c for c in s.CODES if c!=answer[:-1])
                self.assertIsNone(s.verify(wrong,obs))
    def test_receipt_replay(self):
        s=self.s;r=json.loads((ROOT/"benchmarks/stem-equation-discovery-receipt.json").read_text());p=s.dataset()
        self.assertEqual(r["data_sha256"],hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest())
        self.assertEqual(r["heldout_equations"],sorted(s.HOLDOUT))
        self.assertEqual(r["active_query"],s.active_query())
        for arms in r["seeds"].values():
            for mode,a in arms.items():
                path=ROOT/a["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),a["sha256"])
                m=s.sparse_quantum_transformer(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                got=s.evaluate(m,p["test"])
                for cat,d in got.items():
                    self.assertEqual(d,{k:a["test"][cat][k] for k in d})
