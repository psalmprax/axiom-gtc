import sys
import unittest
from pathlib import Path
import numpy as np
# These archived experiments depend on the optional CPU PyTorch ranker stack.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional CPU PyTorch required for archived STEM research tests") from exc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
import stem_fast_proof_execution as q
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_verified_memory as m
class FastExecutionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mem=m.VerifiedMemory.load(ROOT/"benchmarks/data/stem-verified-memory.json")
        cls.index=q.IndexedMemory(cls.mem)
    def test_feature_equality(self):
        parts=t.dataset();states=0
        for g,k,p,trace in parts["train"][:40]+parts["validation"][:20]:
            for ctx,g0,a in trace:
                for act in t.actions(ctx,g0):
                    self.assertEqual(c.features(ctx,g0,act),q.features_fast(ctx,g0,act));states+=1
        self.assertGreater(states,100)
    def test_lookup_order_and_weakening(self):
        # Exhaustive first 64 precompiled candidate rows on selected goals:
        # exact context, reordered, extended and omitted premises.
        tested=0
        for goal,candidates in list(self.mem._index.items())[:80]:
            for ctx,p in candidates[:4]:
                for cx in (ctx,tuple(reversed(ctx)),ctx+("P","P"),ctx[:-1],()):
                    self.assertEqual(self.mem.lookup(cx,goal),self.index.lookup(cx,goal));tested+=1
        self.assertGreater(tested,350)
    def test_immutable_input_and_wrong_goal_guard(self):
        self.assertEqual(self.mem.lookup(("F",),"P"),self.index.lookup(("F",),"P"))
        self.assertEqual(self.mem.lookup(("Q",),"P"),self.index.lookup(("Q",),"P"))
        before=self.mem.entries;self.index.lookup(("P",),"P");self.assertEqual(self.mem.entries,before)
    def test_rank_same_order_on_actual_models(self):
        for mode in ("hybrid","classical"):
            model,_=q.br.load(mode,261264);jit=q.n.NativeRanker(model,mode)
            a,_=q.f.lazy_rank(jit);b,_=q.fast_rank(jit)
            for _,_,_,trace in t.dataset()["validation"][:12]:
                for ctx,g,_ in trace:
                    aa=t.actions(ctx,g)
                    self.assertEqual(list(a(ctx,g,aa)),list(b(ctx,g,aa)))
if __name__=="__main__":unittest.main()
