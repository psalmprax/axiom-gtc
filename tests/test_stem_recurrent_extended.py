"""Finite learned cells, checkpoint hashes, no-oracle composition, abstention."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None, "optional CPU PyTorch STEM experiment")
class StemExtendedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_recurrent_extended as e
        import stem_recurrent_linear as l
        cls.e=e;cls.l=l;torch.set_num_threads(1)
    def test_cells(self):
        e=self.e
        self.assertEqual(len(set(e.cells())),100)
        self.assertEqual(e.product_truth(9,9),(1,8))
        x,y=e.tensors();self.assertEqual(tuple(x.shape),(100,7));self.assertEqual(int((y!=-100).sum()),300)
    def test_actual_checkpoints_and_oracle_free_execution(self):
        e=self.e
        r=json.loads((ROOT/"benchmarks/stem-recurrent-extended-receipt.json").read_text())
        for arms in r["seeds"].values():
            for mode,a in arms.items():
                product=ROOT/a["checkpoint"];carry=ROOT/a["carry_checkpoint"]
                self.assertEqual(hashlib.sha256(product.read_bytes()).hexdigest(),a["sha256"])
                self.assertEqual(hashlib.sha256(carry.read_bytes()).hexdigest(),a["carry_sha256"])
                p=e.load_model(mode,product);c=e.load_model(mode,carry)
                expected=[(x*y%10,x*y//10) for x,y in e.cells()]
                got=e.product_predict(p,e.cells());self.assertEqual(got,expected)
                self.assertEqual(got,[e.product_predict(p,[q])[0] for q in e.cells()])
                self.assertEqual(e.rec.local_score(c),400)
                with patch.object(e,"product_truth",side_effect=AssertionError("oracle")),patch.object(e,"cells",side_effect=AssertionError("cell table")),patch.object(e.rec,"cell_truth",side_effect=AssertionError("oracle")),patch.object(e.rec,"local_data",side_effect=AssertionError("cell table")):
                    pairs=[("999999999999","999999999999"),("0","7"),("123","456")]
                    self.assertEqual(e.multiply(c,p,pairs),[str(int(x)*int(y)) for x,y in pairs])
                    pairs=[("999999999999","17"),("1","99"),("5","0")]
                    self.assertEqual(e.divide(c,pairs),[(str(int(x)//int(y)),str(int(x)%int(y))) if y!="0" else None for x,y in pairs])
                    self.assertEqual(e.fractions(c,p,[("12","18","9","27"),("1","0","2","3")],"+"),[("1","1"),None])
                    self.assertEqual(e.fractions(c,p,[("12","18","9","27")],"*"),[("2","9")])
                    self.assertEqual(e.expression(c,p,[("3","7","2","2","3")],"rational"),[("23","5")])
                    self.assertEqual(self.l.solve(c,[("12","7","2"),("8","11","11"),("0","1","1")]),[("-5","12"),("0","1"),None])
                with patch.object(e,"product_predict",side_effect=lambda m,r:[None]*len(r)):
                    self.assertEqual(e.multiply(c,p,[("9","9")]),[None])
                with patch.object(e.rec,"recurrent",side_effect=lambda m,r,op:[x for x,y in r]):
                    self.assertEqual(e.divide(c,[("99","3")]),[None])
                self.assertTrue(a["composed"]["zero_divisor_rejected"])
                self.assertTrue(all(v["exact"]==v["examples"] for v in a["composed"].values() if isinstance(v,dict)))
    def test_bad_domains(self):
        e=self.e
        for pairs in [(("01","1"),),(("-1","1"),),(("1",""),)]:
            with self.assertRaises(ValueError):e.valid_pairs(pairs)
    def test_qec_receipt(self):
        r=json.loads((ROOT/"benchmarks/stem-recurrent-extended-qec-receipt.json").read_text())
        self.assertEqual(r["target_mask"],"619317511169")
        for p in r["panels"].values():
            self.assertEqual(p["answers"],r["baseline"])
            self.assertGreater(p["ideal_recovery_rounds"],0)
