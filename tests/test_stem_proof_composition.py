"""Model-composed finite proofs, independent resolution trace check and QEC."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
try:
    import torch
    import numpy as np
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None, "optional CPU PyTorch proof experiment")
class ProofCompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_proof_composition as c
        import stem_formal_resolution as r
        cls.c=c;cls.r=r;torch.set_num_threads(1)
    def test_learned_local_cells_and_composed_certificates(self):
        c=self.c;r=json.loads((ROOT/"benchmarks/stem-proof-composition-receipt.json").read_text());rows=c.p.dataset()["test"]
        for arms in r["seeds"].values():
            for mode,a in arms.items():
                path=ROOT/a["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),a["sha256"])
                m=c.Model(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                table=c.inferred(m)
                self.assertEqual(len(table),114);self.assertTrue(all(table[q]==v for q,v in c.local()))
                learn=c.Learned(table)
                # No canonical label or oracle supplied to candidate construction.
                with patch.object(c.p,"group_label",side_effect=AssertionError("oracle")),patch.object(c.p,"topo_label",side_effect=AssertionError("oracle")),patch.object(c.p,"logic_label",side_effect=AssertionError("oracle")):
                    for row in rows:
                        if row[2]!="analysis":self.assertTrue(c.p.verify(row,c.compose(row,learn)))
                self.assertEqual(c.norm((123456789,-999999999,42,0),learn),["norm_bound","v999999999","EOS"])
                self.assertTrue(all(v["verified"]==v["cases"] for v in a["test"].values() if isinstance(v,dict)))
    def test_formal_resolution_certificate(self):
        r=self.r;receipt=json.loads((ROOT/"benchmarks/stem-formal-resolution-receipt.json").read_text())
        for arms in receipt["seeds"].values():
            for a in arms.values():
                self.assertEqual(a["unsat_proved"],48);self.assertEqual(a["sat_witness_verified"],48);self.assertTrue(a["tamper_rejected"])
                e=a["example_proof"];clauses=[tuple(x) for x in e["clauses"]];proof=e["proof"]
                self.assertTrue(r.verify(clauses,e["n"],proof))
                tampered=json.loads(json.dumps(proof));tampered["steps"][0][3][0]^=1
                self.assertFalse(r.verify(clauses,e["n"],tampered))
        self.assertFalse(r.verify([(1,0)],1,{"steps":[],"empty":0}))
        self.assertFalse(r.verify_assignment([(1,0)],1,0));self.assertTrue(r.verify_assignment([(1,0)],1,1))
    def test_qec_receipt(self):
        r=json.loads((ROOT/"benchmarks/stem-proof-qec-receipt.json").read_text())
        self.assertEqual(r["baseline_correct"],114);self.assertEqual(r["target_mask"],"619317511169")
        for a in r["panels"].values():self.assertEqual(a["matched_cells"],114)

    def test_finite_map_certificates(self):
        import stem_finite_maps as f
        r=json.loads((ROOT/"benchmarks/stem-finite-maps-receipt.json").read_text())
        for arms in r["seeds"].values():
            for a in arms.values():
                for x in a.values():self.assertEqual(x["verified"],64);self.assertEqual(x["positive"],32)
        a,b=self.c.p.cyclic(6),self.c.p.cyclic(3)
        self.assertTrue(f.hom_verify(a,b,(0,1,2,0,1,2),("homomorphism",)))
        self.assertFalse(f.hom_verify(a,b,(0,1,2,0,1,1),("homomorphism",)))
        self.assertFalse(f.continuity_verify((0,15),tuple(range(16)),(0,1,2,3),("continuous",)))
