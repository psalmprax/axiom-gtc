import json,tempfile,unittest
from pathlib import Path
import stem_verified_memory as m
import stem_theorem_search as t

class TestVerifiedMemory(unittest.TestCase):
    def setUp(self):
        self.mem=m.VerifiedMemory();self.g=t.I(t.I('P','Q'),t.I('P','Q'));self.p=m.solve(self.g)['proof'];self.mem.admit(self.g,self.p)
    def test_alpha_and_hypothesis_reorder(self):
        g=t.I('R',t.I('S',t.A('S','R')));p=m.solve(g)['proof'];self.mem.admit(g,p)
        q=self.mem.lookup(('R','S'),t.A('R','S'))
        self.assertTrue(m.verify(('R','S'),t.A('R','S'),q))
        q=self.mem.lookup(('S','R','Q'),t.A('R','S'))
        self.assertTrue(m.verify(('S','R','Q'),t.A('R','S'),q))
    def test_bound_levels_weakening(self):
        # A nontrivial implication with a bound hypothesis, under larger context.
        ctx=('P',);g=t.I('Q',t.A('Q','P'));p=('lam','Q',('pair',('h',1),('h',0)))
        self.mem._insert(ctx,g,p)
        h=t.I('R',t.A('R','S'));q=self.mem.lookup(('Q','S'),h)
        self.assertTrue(m.verify(('Q','S'),h,q))
    def test_premise_reduction(self):
        p=('lam','Q',('pair',('h',2),('h',1)))
        g=t.I('Q',t.A('Q','P'));self.mem._insert(('R','P'),g,p)
        q=self.mem.lookup(('S',),t.I('R',t.A('R','S')))
        self.assertTrue(m.verify(('S',),t.I('R',t.A('R','S')),q))
    def test_persistence_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'m.json';self.mem.save(path);restored=m.VerifiedMemory.load(path)
            self.assertEqual(restored.entries,self.mem.entries)
            blob=json.loads(path.read_text());blob['data']['proofs'][0][2]=['h',100];path.write_text(json.dumps(blob))
            with self.assertRaises(ValueError):m.VerifiedMemory.load(path)
            blob['sha256']=m.digest(blob['data']);path.write_text(json.dumps(blob))
            with self.assertRaises(ValueError):m.VerifiedMemory.load(path)
            self.mem.save(path);blob=json.loads(path.read_text());blob['data']['checker_sha256']='bad';blob['sha256']=m.digest(blob['data']);path.write_text(json.dumps(blob))
            with self.assertRaises(ValueError):m.VerifiedMemory.load(path)
    def test_counterexample(self):
        g=t.I('P','Q');a=m.find_counterexample(g);self.mem.admit_counterexample(g,a)
        r=m.solve(t.I('R','S'),memory=self.mem);self.assertEqual(r['status'],'refuted');self.assertEqual(r['memory_hits'],1)
        self.assertTrue(m.check_counterexample(t.I('R','S'),r['counterexample']))
        with self.assertRaises(ValueError):self.mem.admit_counterexample(self.g,a)
    def test_strict_admission_abstain_and_frozen_memory(self):
        with self.assertRaises(ValueError):self.mem.admit(self.g,('h',0))
        with self.assertRaises(ValueError):self.mem.admit(self.g,self.p+('junk',))
        before=self.mem.entries;g=t.I(t.I(t.I('P',t.FALSE),t.FALSE),'P');r=m.solve(g,memory=self.mem,cap=1)
        self.assertEqual(r['status'],'abstain');self.assertLessEqual(r['nodes'],1);self.assertEqual(self.mem.entries,before)
    def test_recurrent_and_frozen_admission(self):
        g=t.I('P',t.A('P','P'));before=self.mem.entries
        r=m.solve(g,memory=self.mem);self.assertTrue(r['verified']);self.assertEqual(self.mem.entries,before)
        r=m.solve(g,memory=self.mem,learn=True);self.assertTrue(r['verified']);self.assertGreaterEqual(self.mem.entries,before)
        r=m.solve(t.I('R',t.A('R','R')),memory=self.mem,cap=1);self.assertEqual(r['status'],'proved');self.assertEqual(r['memory_hits'],1)
    def test_published_snapshot_variants(self):
        p=Path(__file__).parent/'data/stem-verified-memory.json';mem=m.VerifiedMemory.load(p)
        self.assertEqual(mem.entries,628);self.assertEqual(mem.prepare(),9260)
        for g,entries in mem._index.items():
            for ctx,proof in entries:self.assertTrue(m.verify(ctx,g,proof))
    def test_counterexample_digest_recomputed(self):
        g=t.I('P','Q');self.mem.admit_counterexample(g,m.find_counterexample(g))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'m.json';self.mem.save(p);blob=json.loads(p.read_text())
            blob['data']['counterexamples'][0][1]={k:True for k in m.ATOMS};blob['sha256']=m.digest(blob['data']);p.write_text(json.dumps(blob))
            with self.assertRaises(ValueError):m.VerifiedMemory.load(p)
if __name__=='__main__':unittest.main()
