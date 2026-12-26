"""Cost labels, structural invariance, fresh theorem separation and formal verification."""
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
@unittest.skipUnless(torch is not None, "optional CPU PyTorch ranker experiment")
class StemCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_cost_ranker as c
        cls.c=c;torch.set_num_threads(1)
    def test_feature_and_state_invariance(self):
        c=self.c;t=c.t
        ctx=(t.A(t.P,t.Q),t.I(t.Q,t.R),t.P);g=t.R
        a=("expand",0);f=c.features(ctx,g,a)
        reversed_ctx=tuple(reversed(ctx))
        self.assertEqual(f,c.features(reversed_ctx,g,("expand",2)))
        def rename(z):
            if isinstance(z,str):return {"P":"S","Q":"P","R":"Q","S":"R"}.get(z,z)
            return (z[0],rename(z[1]),rename(z[2]))
        changed=tuple(rename(z) for z in reversed_ctx);newg=rename(g)
        self.assertEqual(f,c.features(changed,newg,("expand",2)))
        self.assertEqual(c.canonical_state(ctx,g),c.canonical_state(changed,newg))
    def test_forced_rollout_and_candidate_labels(self):
        c=self.c;t=c.t
        proof,n=c.rollout((),t.I(t.P,t.P),96,force=("intro",-1));self.assertTrue(t.check(t.I(t.P,t.P),proof))
        proof,n=c.rollout((),t.I(t.P,t.P),96,force=("left",-1));self.assertIsNone(proof)
        p=t.dataset();tr,seen,meta=c.labels(p["train"],canonical=True);va,_,vm=c.labels(p["validation"],seen,canonical=True)
        r=json.loads((ROOT/"benchmarks/stem-cost-ranker-canonical-receipt.json").read_text())
        self.assertEqual({**meta,"pairs":len(c.pairs(tr))},r["train"])
        self.assertEqual({**vm,"pairs":len(c.pairs(va))},r["validation"])
    def test_strict_fresh_and_checkpoint_replay(self):
        c=self.c;t=c.t;parts=t.dataset();a=c.fresh(parts);b=c.fresh(parts,261266,a);f=c.fresh(parts,261268,a+b,True)
        prior={c.canonical_state((),v[0]) for k in ("train","validation","test") for v in parts[k]}|{c.canonical_state((),x) for x in a+b}
        sig={c.canonical_state((),x) for x in f};self.assertEqual(len(sig),120);self.assertFalse(sig&prior)
        r=json.loads((ROOT/"benchmarks/stem-cost-ranker-canonical-receipt.json").read_text())
        strict=json.loads((ROOT/"benchmarks/stem-cost-ranker-strict-receipt.json").read_text())
        self.assertEqual(hashlib.sha256(json.dumps(f).encode()).hexdigest(),strict["fresh_sha256"])
        for seed,arms in r["seeds"].items():
            for mode,v in arms.items():
                path=ROOT/v["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),v["sha256"])
                m=c.Model(mode,r["feature_dims"])
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                rank,_=c.scorer(m,True);got=c.panel(f,rank,128)
                self.assertEqual(got["proved"],strict["seeds"][seed][mode]["proved"])
                self.assertEqual(got["nodes"],strict["seeds"][seed][mode]["nodes"])
    def test_lean_and_qec_receipts(self):
        for name in ("stem-cost-ranker-lean-receipt.json","stem-cost-canonical-lean-receipt.json","stem-cost-strict-lean-receipt.json","stem-cost-old-lean-receipt.json"):
            r=json.loads((ROOT/"benchmarks"/name).read_text())
            self.assertTrue(all(v["rejected"] for v in r["negative_controls"].values()))
            for path,v in r["files"].items():
                self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),v["sha256"])
                self.assertEqual(v["axiom_free"],v["declarations"]);self.assertEqual(v["exit_code"],0)
        q=json.loads((ROOT/"benchmarks/stem-cost-ranker-qec-receipt.json").read_text())
        self.assertTrue(all(v["max_score_error"]<2e-5 for v in q["panels"].values()))

    def test_cache_and_old_compare_evidence(self):
        r=json.loads((ROOT/"benchmarks/stem-cost-ranker-cache-receipt.json").read_text())
        for arms in r["seeds"].values():
            for a in arms.values():
                for runs in a.values():self.assertTrue(all(v["proved"]==120 for v in runs["runs"]))
                self.assertLess(a["feature_cache"]["runs"][0]["candidate_scores_computed"],a["state_cache"]["runs"][0]["candidate_scores_computed"])
        old=json.loads((ROOT/"benchmarks/stem-cost-ranker-old-compare-receipt.json").read_text())
        self.assertEqual(len(old["seeds"]),2)
