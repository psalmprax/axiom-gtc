"""Finite transition coverage, checkpoint replay, and solver-free execution."""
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
@unittest.skipUnless(torch is not None, "optional CPU PyTorch STEM experiment")
class StemRecurrentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_recurrent_arithmetic as s
        cls.s=s;torch.set_num_threads(1)
    def test_complete_transition_table(self):
        rows=self.s.local_data()
        self.assertEqual(len(rows),400)
        self.assertEqual(len({p for p,a in rows}),400)
        self.assertEqual(self.s.cell_truth("a",9,9,1),(9,1))
        self.assertEqual(self.s.cell_truth("m",0,9,1),(0,1))
        self.assertEqual(self.s.cell_truth("m",1,0,1),(0,0))
    def test_replay_checkpoints_without_truth_in_inference(self):
        import hashlib
        r=json.loads((ROOT/"benchmarks/stem-recurrent-arithmetic-receipt.json").read_text())
        for arms in r["seeds"].values():
            for mode,a in arms.items():
                path=ROOT/a["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),a["sha256"])
                m=self.s.sparse_quantum_transformer(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                self.assertEqual(self.s.local_score(m),a["best_local_exact"])
                requests=[(op,u,v,c) for op in ("a","m") for u in range(10) for v in range(10) for c in range(2)]
                # Independently compare singleton with batched outputs.
                batched=self.s.predict(m,requests)
                singleton=[self.s.predict(m,[q])[0] for q in requests]
                self.assertEqual(batched,singleton)
                # Composition must not access the training oracle or local table.
                with patch.object(self.s,"cell_truth",side_effect=AssertionError("oracle called")),patch.object(self.s,"local_data",side_effect=AssertionError("table called")):
                    self.assertEqual(self.s.panel(m),a["heldout_composed"])
                    for invalid in [(("01","1"),),(("-1","1"),),(("1",""),)]:
                        with self.assertRaises(ValueError):self.s.recurrent(m,invalid,"a")
                if a["best_local_exact"]==400:
                    self.assertEqual(self.s.recurrent(m,[("9"*80,"1")],"a"),["1"+"0"*80])
                    self.assertEqual(self.s.recurrent(m,[("1","1"+"0"*79)],"m"),["-"+"9"*79])
