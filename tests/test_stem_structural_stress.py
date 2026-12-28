import json
import gzip
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
# These archived experiments depend on the optional CPU PyTorch ranker stack.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional CPU PyTorch required for archived STEM research tests") from exc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
import stem_structural_stress as s
import stem_independent_panel as ind

class StructuralStressTests(unittest.TestCase):
    def test_explicit_certificates(self):
        for p in s.templates("P",s.I("Q","R"),s.O("R","S"),s.A("S","P")).values():
            g=ind.infer_index(p)
            self.assertTrue(ind.check_proof(g,p))
            self.assertFalse(ind.check_proof("F",p))
    def test_frozen_panel(self):
        rows=json.loads(gzip.decompress((ROOT/"benchmarks/data/stem-structural-stress-panel.json.gz").read_bytes()))
        self.assertEqual(len(rows),180)
        seen=set();positive=negative=0
        for row in rows:
            g=ind.tuple_tree(row["formula"]);key=s.c.canonical_state((),g)
            self.assertNotIn(key,seen);seen.add(key)
            if row["expected"]:
                self.assertTrue(ind.check_proof(g,ind.tuple_tree(row["certificate"])));positive+=1
            else:
                self.assertTrue(ind.verify_model(g,row["countermodel"]));negative+=1
        self.assertEqual((positive,negative),(144,36))
    def test_portfolio_budget_and_no_false_acceptance(self):
        g=s.I("P","P")
        calls=[]
        def fake(goal,role,cap,models,memory):
            calls.append(cap)
            return (None,cap) if len(calls)==1 else (("lam","P",("h",0)),1)
        with patch.object(s,"route",fake):
            p,nodes=s.solve(g,("symbolic","hybrid_261264_memory",.25),16,{},None)
        self.assertEqual(calls,[4,12]);self.assertEqual(nodes,5);self.assertTrue(ind.check_proof(g,p))
        with patch.object(s,"route",return_value=(("h",0),1)):
            with self.assertRaises(ValueError):s.solve(g,("symbolic",None,1),16,{},None)
        with patch.object(s,"route",return_value=(None,17)):
            with self.assertRaises(ValueError):s.solve(g,("symbolic",None,1),16,{},None)
if __name__=="__main__":unittest.main()
