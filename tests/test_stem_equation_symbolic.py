"""Independent exact polynomial recovery and neural arithmetic search controls."""
import json
from fractions import Fraction as Q
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
try:
    import torch
    import sympy
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None, "optional CPU PyTorch and SymPy")
class StemEquationSymbolicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_open_polynomial_discovery as poly
        import stem_learned_equation_search as learn
        cls.poly=poly;cls.learn=learn;torch.set_num_threads(1)
    def test_exact_recovery_and_family_rejection(self):
        p=self.poly
        points=[x for x in p.GRID if sum(x)<=3];self.assertEqual(len(p.design(points)),20)
        c=tuple(Q(i-10,i%4+1) for i in range(20));y=[p.dot(p.features(x),c) for x in points]
        self.assertEqual(p.solve(points,y),c);self.assertEqual(p.independent(points,y),c)
        r=p.recover(points,lambda x:p.dot(p.features(x),c)+x[0]**4,[(5,0,0)])
        self.assertEqual(r["status"],"holdout_rejected")
        self.assertEqual(p.recover([x for x in p.GRID if x[0]==x[2]],lambda x:0,[(5,0,0)])["status"],"rank_deficient")
    def test_learned_signed_no_oracle(self):
        s=self.learn;add=s.ext.load_model("hybrid",ROOT/"benchmarks/data/stem-recurrent-checkpoints/stem-recurrent-hybrid-261229.npz")
        prod=s.ext.load_model("hybrid",ROOT/"benchmarks/data/stem-product-checkpoints/stem-product-hybrid-261231.npz")
        req=[(c,x) for c in s.eq.CODES for x in [(-7,12,3),(15,-4,9),(-3,-8,-2),(0,17,-10)]]
        expected=[str(s.eq.direct(c,x)) for c,x in req]
        with patch.object(s.eq,"direct",side_effect=AssertionError("oracle")),patch.object(s.eq,"poly_value",side_effect=AssertionError("oracle")),patch.object(s.rec,"cell_truth",side_effect=AssertionError("oracle")),patch.object(s.ext,"product_truth",side_effect=AssertionError("oracle")):
            self.assertEqual(s.evaluate(add,prod,req),expected)
    def test_receipts(self):
        r=json.loads((ROOT/"benchmarks/stem-open-polynomial-discovery-receipt.json").read_text())
        self.assertEqual(r["nominal_exact"],40);self.assertEqual(r["quartic_rejected"],20);self.assertEqual(r["rank_deficient_abstained"],12)
        r=json.loads((ROOT/"benchmarks/stem-learned-equation-search-receipt.json").read_text())
        for arms in r["seeds"].values():
            for a in arms.values():
                self.assertEqual(a["learned_value_mismatches"],0)
                self.assertEqual(a["signed_out_of_grid_exact"],a["signed_out_of_grid_cases"])
                self.assertTrue(all(v["cases"]==v["correct_selection_or_abstention"] for v in a["categories"].values()))
        q=json.loads((ROOT/"benchmarks/stem-equation-qec-receipt.json").read_text())
        for p in q["panels"].values():self.assertEqual(p["proposals"],q["baseline_proposals"])
