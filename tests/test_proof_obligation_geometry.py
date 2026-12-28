import os
import random
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmarks'))
from stem_independent_panel import infer_index
from axiom_gtc.proof_obligation_geometry import obligation_chart,candidate_geometry,obligation_chart_dijkstra,share_proof,proof_size,cost_only_signature

I=lambda a,b:('I',a,b)
A=lambda a,b:('A',a,b)
O=lambda a,b:('O',a,b)

class GeometryProofTests(unittest.TestCase):
    def test_exact_witnesses_and_cycles(self):
        ctx=(A(I('P','Q'),I('Q','R')), 'P',I('R','P'),I('S','Q'))
        goal=O(A('Q','R'),'S')
        chart=obligation_chart(ctx,goal)
        self.assertIsNotNone(chart.lookup(goal))
        for f,n,p in chart.entries:
            self.assertEqual(infer_index(p,ctx),f)
            self.assertGreater(n,0)
        self.assertIsNone(chart.lookup('S'))
    def test_restriction_not_refutation(self):
        g=I(I('P','Q'),I(I('Q','R'),I('P','R')))
        c=obligation_chart((),g)
        self.assertIsNone(c.lookup(g)) # valid but requires context opening
        self.assertEqual(c.signature()[0],0.)
    def test_cost_and_alpha_invariance(self):
        ctx=('P',I('P','Q'),I('Q','R'));g='R'
        x=obligation_chart(ctx,g)
        self.assertEqual(x.lookup(g)[0],5)
        for f,n,p in x.entries:self.assertEqual(infer_index(p,ctx),f)
        self.assertEqual(x.signature(),obligation_chart(tuple(reversed(ctx)),g).signature())
        self.assertEqual(x.signature(),obligation_chart(('S',I('S','Q'),I('Q','P')),'P').signature())
        self.assertEqual(len(candidate_geometry(ctx,g,[(ctx,'Q')],[0.]*33)),59)
    def test_false_identity_and_cap(self):
        c=obligation_chart(('F',),I('P','P'))
        for f,n,p in c.entries:self.assertEqual(infer_index(p,('F',)),f)
        self.assertEqual(c.lookup(I('P','P'))[0],2)
        self.assertIsNone(obligation_chart(('P',I('P','Q')),'Q',1).lookup('Q'))

class DijkstraProofTests(unittest.TestCase):
    def test_exact_costs_and_independent_witnesses(self):
        rng=random.Random(920617)
        def f(depth):
            if depth==0 or rng.random()<.3:return rng.choice(('P','Q','R','S','F'))
            return rng.choice((I,A,O))(f(depth-1),f(depth-1))
        for _ in range(500):
            ctx=tuple(f(3) for j in range(rng.randrange(1,9)));g=f(3);cap=rng.randrange(1,64)
            a=obligation_chart(ctx,g,cap);b=obligation_chart_dijkstra(ctx,g,cap)
            self.assertEqual(a.signature(),b.signature())
            self.assertEqual(a.signature(),cost_only_signature(ctx,g,cap))
            self.assertEqual({f:n for f,n,p in a.entries},{f:n for f,n,p in b.entries})
            for q,n,p in b.entries:self.assertEqual(infer_index(p,ctx),q)

class SharingTests(unittest.TestCase):
    def test_repeated_chain_and_binders(self):
        ctx=('P',I('P','Q'),I('Q','R'))
        chain=('app',('h',2),('app',('h',1),('h',0)))
        original=('pair',chain,('pair',chain,('lam','S',('pair',chain,('h',3)))))
        compact=share_proof(original,len(ctx))
        self.assertLess(proof_size(compact),proof_size(original))
        self.assertEqual(infer_index(original,ctx),infer_index(compact,ctx))
    def test_do_not_capture_nested_binders(self):
        a=('lam','P',('pair',('h',0),('h',0)))
        b=('lam','Q',('pair',('h',0),('h',0)))
        p=('pair',a,b)
        self.assertEqual(infer_index(p),infer_index(share_proof(p,0)))
    def test_many_chart_witnesses(self):
        rng=random.Random(921703)
        for _ in range(120):
            a,b,c,d=rng.sample(('P','Q','R','S'),4)
            ctx=(a,I(a,b),I(b,c),I(c,d))
            goal=A(A(d,c),A(d,d));chart=obligation_chart_dijkstra(ctx,goal)
            term=chart.lookup(goal)[1];compact=share_proof(term,len(ctx))
            self.assertLessEqual(proof_size(compact),proof_size(term))
            self.assertEqual(infer_index(compact,ctx),goal)

if __name__=='__main__':unittest.main()
