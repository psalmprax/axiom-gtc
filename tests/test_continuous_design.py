from itertools import product
import unittest
import numpy as np
from axiom_gtc.continuous_design import digitize
from axiom_gtc.optimal_resolution import optimize


class ContinuousDesignTests(unittest.TestCase):
    def test_exact_joint_support(self):
        for seed in range(24):
            g=np.random.default_rng(seed)
            m=g.integers(-9,10,(3,4))
            lo=m-g.integers(0,4,m.shape)
            hi=m+g.integers(0,3,m.shape)
            d=digitize(lo,hi,[[i,i] for i in range(4)],bias=(-6,7),quantum=4)
            for i in range(4):
                got=set()
                for j,(world,b2) in enumerate(d.witnesses):
                    if world==i:
                        got.update(product(*(range(a,z+1) for a,z in zip(d.lower[:,j],d.upper[:,j]))))
                # Independent inverse test. Intersect all per-channel constraints.
                want=set()
                for obs in product(range(-6,7),repeat=3):
                    a=max([-6]+[4*k-2-int(hi[j,i]) for j,k in enumerate(obs)])
                    z=min([7]+[4*k+2-int(lo[j,i]) for j,k in enumerate(obs)])
                    if a<=z:want.add(obs)
                self.assertEqual(got,want)

    def test_correlation_and_failure(self):
        p=[[0,0],[0,6]]
        t=[[0,0],[1,1]]
        d=digitize(p,p,t,bias=(-5,5),quantum=2)
        r=d.plan([1,4],depth=2,tolerance=0)
        self.assertTrue(r['optimal'])
        self.assertEqual(r['checked']['cost'],5)
        for i in (0,1):
            for b in range(-5,6):
                dec=d.decode([1,4],r,lambda j:(p[j][i]+b+1)//2,depth=2)
                self.assertEqual(dec['interval'],[i,i])
        with self.assertRaises(ValueError):digitize(p,p,t,bias=(-5,5),quantum=2,budget=1)
        with self.assertRaises(ValueError):digitize(p,p,t,bias=(-5,5),quantum=3)
