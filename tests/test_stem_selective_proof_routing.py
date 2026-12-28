import gzip,json,sys,unittest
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
import stem_selective_proof_routing as r
import stem_fast_proof_receipt as receipt
import stem_independent_panel as ind
class RouterTests(unittest.TestCase):
    def test_expansion_budget_preserved(self):
        calls=[]
        def sym(g,cap):
            calls.append(cap)
            return None,cap
        def neural(g,rank,index,cap,**kw):
            calls.append(cap)
            return {"proof":("lam","P",("h",0)),"nodes":1}
        with patch.object(r.ind,"symbolic_search",sym),patch.object(r.m,"solve",neural),patch.object(r.q,"fast_rank",return_value=(None,{"scores":0})):
            p,n,lc,qr=r.solve(("I","P","P"),"symbolic_hybrid_25",32,{"hybrid":None},None)
        self.assertEqual(calls,[8,24]);self.assertEqual(n,9);self.assertEqual(lc,1);self.assertTrue(ind.check_proof(("I","P","P"),p))
    def test_packed_receipt_lossless(self):
        raw={"results":{"panel":{"model":{"32":{"base":{"runs":[{"rows":[{"id":"a","proved":True,"seconds":.01}]}]},"all":{"runs":[{"rows":[{"id":"a","proved":True,"seconds":.005}]}]}}}}}}
        self.assertEqual(receipt.unpack(receipt.pack(raw)),raw)
    def test_fresh_panel_certificates(self):
        rows=r.load(ROOT/"benchmarks/data/stem-fast-proof-fresh-panel.json.gz")
        self.assertEqual(len(rows),180)
        for row in rows:
            if row["expected"]:self.assertTrue(ind.check_proof(row["formula"],ind.tuple_tree(row["certificate"])))
            else:self.assertTrue(ind.verify_model(row["formula"],row["countermodel"]))
if __name__=="__main__":unittest.main()
