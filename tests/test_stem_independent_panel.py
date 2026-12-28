"""Proof and countermodel mutations and actual frozen checkpoint replay."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

D=Path(__file__).resolve().parents[1]/"benchmarks"
sys.path.insert(0,str(D))

from stem_independent_author import positives, negatives, countermodel, tuple_tree
from stem_independent_panel import (
    I, P, Q, F, check_proof, load_panel, unseen_panel, verify_panel, verify_model,
    evaluate_symbolic, evaluate_ranker, infer_named,
)


class IndependentPanelTests(unittest.TestCase):
    def test_authored_frozen_and_independent_labels(self):
        rows=load_panel()
        self.assertEqual(len(rows),55)
        self.assertEqual(verify_panel(),{"cases":55,"constructive_proofs_checked":39,
            "kripke_countermodels_checked":16,"classically_valid_but_constructively_invalid":11})
        original=positives()+negatives()
        for row in original:
            if not row["expected"]:row["countermodel"]=countermodel(row["formula"])
        for a,b in zip(rows,original,strict=True):
            self.assertEqual(json.loads(json.dumps(a)),json.loads(json.dumps(b)))
        unseen=unseen_panel()
        self.assertEqual({r["id"] for r in rows}-{r["id"] for r in unseen},{"p26"})
        self.assertEqual(sum(r["expected"] for r in unseen),38)

    def test_invalid_proof_and_model_rejected(self):
        rows=load_panel()
        f=next(r for r in rows if r["expected"])
        bad=copy.deepcopy(f)
        bad["certificate"]=("lam","p",P,"missing")
        with self.assertRaises(ValueError):verify_panel([bad])
        self.assertFalse(check_proof(I(P,Q),("lam",P,("h",0))))
        self.assertFalse(check_proof(I(P,P),("lam",P,("h",True))))
        self.assertFalse(check_proof(I(P,P),("lam",P,("h",0,1))))
        n=next(r for r in rows if not r["expected"])
        bad=copy.deepcopy(n["countermodel"])
        bad["valuation"][P]=1<<len(bad["successors"])
        with self.assertRaises(ValueError):verify_model(n["formula"],bad)

    def test_symbolic_full_positive_coverage_and_no_false_proofs(self):
        report=evaluate_symbolic(node_cap=128,rows=unseen_panel())
        self.assertEqual((report["proved"],report["false_proofs"]),(38,0))
        self.assertEqual(report["cases"],54)
        for row in report["rows"]:
            self.assertLessEqual(row["nodes"],128)

    def test_actual_native_checkpoint_replay(self):
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            self.skipTest("optional CPU PyTorch required for trained-checkpoint replay")
        from stem_independent_benchmark import models
        from stem_native_ranker_fresh import lazy_rank
        rank,_=lazy_rank(models()["hybrid_261264"])
        r=evaluate_ranker(rank,node_cap=128,rows=unseen_panel())
        self.assertEqual((r["proved"],r["false_proofs"]),(37,0))

    def test_receipt_integrity_and_proof_export(self):
        receipt=json.loads((D/"stem_independent_receipt.json").read_text())
        self.assertEqual(receipt["unseen_cases"],54)
        for path,sha in receipt["source_hashes"].items():
            self.assertEqual(hashlib.sha256((D/path).read_bytes()).hexdigest(),sha)
        for rule,arms in receipt["results"].items():
            for arm,entry in arms.items():
                self.assertEqual(len(entry["runs"]),3)
                for run in entry["runs"]:
                    self.assertEqual(run["false_proofs"],0)
                    self.assertLessEqual(run["proved"],38)
        proof=(D/"stem_independent_proofs.lean").read_bytes()
        self.assertEqual(hashlib.sha256(proof).hexdigest(),receipt["proof_export_sha256"])
        self.assertEqual(sum(line.startswith(b"theorem ") for line in proof.splitlines()),
                         receipt["lean_declarations_exported_not_yet_kernel_checked"])
        self.assertNotIn(b"sorry",proof)
        self.assertNotIn(b"axiom ",proof)


if __name__=="__main__":
    unittest.main()
