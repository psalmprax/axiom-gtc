import gzip,json,sys,unittest
from pathlib import Path
# These archived experiments depend on the optional CPU PyTorch ranker stack.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional CPU PyTorch required for archived STEM research tests") from exc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
import stem_forward_proof as f
import stem_forward_routing_benchmark as b
import stem_independent_panel as ind
class ForwardProofTests(unittest.TestCase):
    def test_derivation_and_budget(self):
        # ((P ∧ (P → Q)) → Q) requires projection and modus ponens.
        g=f.I(f.A("P",f.I("P","Q")),"Q")
        p,stats=f.focused_forward(g,32)
        self.assertTrue(ind.check_proof(g,p))
        self.assertGreaterEqual(stats["derived_facts"],3)
        self.assertEqual(stats["nodes"],stats["states"]+stats["derived_facts"])
        for cap in range(1,stats["nodes"]):
            p2,s=f.focused_forward(g,cap)
            self.assertIsNone(p2);self.assertLessEqual(s["nodes"],cap)
    def test_new_template_witnesses(self):
        for p in b.new_templates("P",f.A("Q","R"),f.O("R","S"),f.I("S","P")).values():
            g=ind.infer_index(p);self.assertTrue(ind.check_proof(g,p))
    def test_no_false_acceptance_and_bad_rank(self):
        formula=f.I(f.O("P","Q"),f.I(f.O("R","S"),f.F))
        p,stats=f.focused_forward(formula,128)
        self.assertIsNone(p);self.assertLessEqual(stats["nodes"],128)
        with self.assertRaises(ValueError):f.focused_forward(formula,128,case_rank=lambda cx,g,aa:[("cases",999)])
    def test_negative_budget(self):
        with self.assertRaises(ValueError):f.focused_forward("P",0)
    def test_reference_fresh_panels(self):
        for name in ("stem-forward-routing-panel.json.gz","stem-case-focusing-panel.json.gz"):
            raw=gzip.decompress((ROOT/"benchmarks/data"/name).read_bytes());rows=json.loads(raw)
            self.assertEqual(len(rows),180)
            for r in rows:
                g=ind.tuple_tree(r["formula"])
                if r["expected"]:self.assertTrue(ind.check_proof(g,ind.tuple_tree(r["certificate"])))
                else:self.assertTrue(ind.verify_model(g,r["countermodel"]))
if __name__=="__main__":unittest.main()
