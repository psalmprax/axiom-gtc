import itertools,unittest,random
from axiom_gtc.parity_path_refiner import ParityPathRefiner
class TestRefiner(unittest.TestCase):
    def test_exact_xor_and_lower_cost(self):
        keys=[(1,1),(2,0),(3,2),(4,0),(7,1),(1,0)];cost=[4.,4.,1.,1.,2.,.5]
        obj=ParityPathRefiner(keys,cost);start=(0,1)
        r=obj.refine([start],3)
        self.assertEqual(obj.syndrome(r["paths"][0]),3)
        self.assertLess(obj.score(r["paths"][0]),obj.score(start));self.assertEqual(r["paths"][0],(2,))
        for p in r["paths"]:self.assertEqual(obj.syndrome(p),3)
    def test_exhaustive_pair_options(self):
        r=random.Random(2773);keys=[(r.randrange(1,64),r.randrange(8)) for _ in range(32)];cost=[r.random()+.1 for _ in keys]
        obj=ParityPathRefiner(keys,cost)
        for d in range(64):
            allpairs=[p for k in (0,1,2) for p in itertools.combinations(range(len(keys)),k) if obj.syndrome(p)==d]
            found=obj.options(d)
            if not allpairs:self.assertFalse(found)
            else:
                self.assertAlmostEqual(obj.score(found[0]),min(obj.score(p) for p in allpairs));self.assertTrue(all(obj.syndrome(p)==d for p in found))
    def test_refusal(self):
        q=ParityPathRefiner([(1,0)],[1.])
        with self.assertRaises(ValueError):q.refine([(0,)],0)
