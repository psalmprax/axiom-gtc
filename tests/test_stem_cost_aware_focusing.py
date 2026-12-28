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
import stem_cost_aware_focusing as q
import stem_learned_case_focusing as cf
import stem_independent_panel as ind
class CostAwareTests(unittest.TestCase):
    def test_select_does_not_trade_accuracy_for_speed(self):
        old={arm:{"proved":3,"seconds":1.0} for arm in cf.ARMS}
        fresh={arm:{"runs":[{"proved":3}],"median_seconds":1.0} for arm in cf.ARMS}
        old["hybrid"]["proved"]=4;fresh["hybrid"]["runs"][0]["proved"]=4
        old["forward"]["seconds"]=.0001;fresh["forward"]["median_seconds"]=.0001
        arm,target,scores=q.choose({"development":{"32":{"results":old}},"fresh":{"32":fresh}},32)
        self.assertEqual((arm,target),("hybrid",(4,4)));self.assertFalse(scores["forward"]["eligible"])
    def test_choose_cheaper_equal_accuracy(self):
        prior=json.loads(gzip.decompress((ROOT/"benchmarks/stem-case-focusing-receipt.json.gz").read_bytes()))
        self.assertEqual(q.choose(prior,128)[0],"forward_then_classical")
    def test_final_panel_disjoint_and_certified(self):
        fresh=q.oldroute.load(ROOT/"benchmarks/data/stem-cost-aware-panel.json.gz")
        prior=q.oldroute.load(ROOT/"benchmarks/data/stem-forward-routing-panel.json.gz")+q.oldroute.load(ROOT/"benchmarks/data/stem-case-focusing-panel.json.gz")
        key=lambda r:q.c.canonical_state((),r["formula"])
        self.assertEqual(len({key(r) for r in fresh}),180)
        self.assertFalse({key(r) for r in fresh}&{key(r) for r in prior})
        for row in fresh:
            if row["expected"]:self.assertTrue(ind.check_proof(row["formula"],ind.tuple_tree(row["certificate"])))
            else:self.assertTrue(ind.verify_model(row["formula"],row["countermodel"]))
if __name__=="__main__":unittest.main()
