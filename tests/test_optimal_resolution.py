import unittest
from functools import lru_cache
import numpy as np
from axiom_gtc.optimal_resolution import optimize,shared_offset

class OptimalTests(unittest.TestCase):
    def test_bruteforce(self):
        for seed in range(25):
            rng=np.random.default_rng(seed)
            m=rng.integers(0,8,(5,6))
            lo=m-rng.integers(0,2,m.shape); hi=m+rng.integers(0,2,m.shape)
            t=np.c_[np.arange(6),np.arange(6)]
            prices=[int(i) for i in rng.integers(1,8,5)]
            @lru_cache(None)
            def brute(states,d):
                if max(states)-min(states)<=1:return 0
                if not d:return float('inf')
                out=float('inf')
                for j,price in enumerate(prices):
                    parts={tuple(i for i in states if lo[j,i]<=v<=hi[j,i])
                           for v in range(-1,9)}
                    out=min(out,price+max(brute(s,d-1) for s in parts if s))
                return out
            want=brute(tuple(range(6)),3)
            r=optimize(lo,hi,prices,t,depth=3,tolerance=1)
            self.assertTrue(r['optimal'])
            self.assertEqual(r.get('checked',{}).get('cost',float('inf')),want)
    def test_persistent_calibration(self):
        lo,hi,t=shared_offset([[0,0],[0,2]],[-2,-1,0,1,2],[0,0],[[0,0],[1,1]])
        r=optimize(lo,hi,[1,3],t,depth=2,tolerance=0)
        self.assertEqual(r['checked']['cost'],4)
        self.assertTrue(r['optimal'])
        self.assertFalse(optimize(lo,hi,[1,3],t,depth=2,tolerance=0,budget=1)['optimal'])
