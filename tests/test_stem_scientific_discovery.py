"""Numerical discovery, disjoint scientific splits, and learned certificates."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
try:
    import numpy as np
    import scipy
    import torch
except ImportError:
    np=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(np is not None, "optional NumPy/SciPy/Torch science research")
class StemScienceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_scientific_discovery as s
        import stem_scientific_certificate as c
        cls.s=s;cls.c=c;torch.set_num_threads(1)
    def test_new_composition_not_predeclared(self):
        s=self.s;rng=np.random.default_rng(6928);x=rng.uniform(.2,4,(100,2))
        y=(2+3*x[:,0]*x[:,1]-2*x[:,1]**2)/(1+.3*x[:,0])
        m,a=s.fit_search(x[:60],y[:60],x[60:80],y[60:80],robust=True)
        self.assertTrue(a["admitted"]);self.assertEqual(set(m["features"]),{"1","x*z","z^2"});self.assertEqual(m["denominator"],"x")
        np.testing.assert_allclose(s.predict(m,x[80:]),y[80:],atol=1e-8,rtol=1e-8)
    def test_controls_and_splits(self):
        s=self.s;r=json.loads((ROOT/"benchmarks/stem-scientific-discovery-receipt.json").read_text())
        self.assertTrue(r["controls"]["undersampled_abstained"])
        self.assertFalse(any(c["admitted"] for c in r["controls"]["outside_family"]))
        for name,n in (("Misra1a",14),("Chwirut1",214)):
            p=ROOT/"benchmarks/data/stem-nist"/(name+".csv");v=np.loadtxt(p,delimiter=",",skiprows=1)
            self.assertEqual(len(v),n);rr=r["nist"][name]
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),rr["csv_sha256"])
            a,b,c=(set(rr[k]) for k in ("train_x","validation_x","test_x"))
            self.assertFalse(a&b or a&c or b&c);self.assertEqual(a|b|c,set(v[:,0]))
            for arm in ("robust","ols"):
                m=rr["arms"][arm]["model"];sel=np.isin(v[:,0],list(c))
                pred=s.predict(m,v[sel,0:1]/rr["x_scale"])
                self.assertAlmostEqual(s.metric(v[sel,1],pred)["rmse"],rr["arms"][arm]["test"]["rmse"],places=10)
    def test_exact_learned_certificate(self):
        c=self.c;r=json.loads((ROOT/"benchmarks/stem-scientific-discovery-receipt.json").read_text())
        rec=json.loads((ROOT/"benchmarks/stem-scientific-certificate-receipt.json").read_text())
        self.assertGreaterEqual(len(rec["selected_cases"]),3)
        for arms in rec["seeds"].values():
            for rows in arms.values():self.assertTrue(all(v["exact"]==v["points"] for v in rows))
        row=next(x for x in r["synthetic"] if x["case"]==4 and x["condition"]=="clean");m=row["arms"]["robust"]["model"];coef=c.rationalize(m)
        add=c.ext.load_model("hybrid",ROOT/"benchmarks/data/stem-recurrent-checkpoints/stem-recurrent-hybrid-261229.npz")
        prod=c.ext.load_model("hybrid",ROOT/"benchmarks/data/stem-product-checkpoints/stem-product-hybrid-261231.npz")
        points=[(0,0),(1,3),(5,4)];expected=[c.exact_value(m,coef,*p) for p in points]
        with patch.object(c,"exact_value",side_effect=AssertionError("oracle")),patch.object(c.ext,"product_truth",side_effect=AssertionError("oracle")):
            self.assertEqual(c.learned_values(add,prod,m,coef,points),expected)
    def test_robust_followup_receipt(self):
        r=json.loads((ROOT/"benchmarks/stem-scientific-robust-followup-receipt.json").read_text())
        self.assertEqual(len(r["fresh"]),8)
        for row in r["fresh"]:
            for a in row["arms"].values():
                self.assertIn("ambiguity_audit",a["selection"])
                self.assertIsNotNone(a["relative_test_rmse"])
        for name in ("Misra1a","Chwirut1"):
            self.assertIsNotNone(r["real"][name]["published_family_train_fit"]["test"]["rmse"])

    def test_discrimination_scope_and_counts(self):
        r=json.loads((ROOT/"benchmarks/stem-scientific-discrimination-receipt.json").read_text())
        for name,(lo,hi) in {"Misra1a":(77.6,760.0),"Chwirut1":(.5,6.)}.items():
            v=r[name];self.assertEqual(v["bootstrap_success"],60)
            q=v["max_nominal_separation"];self.assertTrue(lo-1e-10<=q["x"]<=hi+1e-10)
            self.assertAlmostEqual(q["absolute_difference"],abs(q["candidate"]-q["published_family"]),places=12)
            self.assertGreaterEqual(q["iid_repeat_count_for_80pct_known_model"],1)
