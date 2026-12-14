import os
import random
import unittest
from fractions import Fraction
from itertools import product
from axiom_gtc import NativeEngine, live_chain_plan, execute_live_chain, execute_chain
from axiom_gtc.live import MAX_LIVE_ENTRIES


def schedules(i,j):
    if i==j:
        yield i
    else:
        for k in range(i,j):
            for left in schedules(i,k):
                for right in schedules(k+1,j):
                    for rf in (0,1):
                        yield left,right,rf


def simulate(d, tree):
    # Independent exhaustive execution model: allocate a result, then release
    # both input temporaries. Original matrices remain allocated throughout.
    live=sum(a*b for a,b in zip(d,d[1:])); peak=live; work=0
    def run(node):
        nonlocal live,peak,work
        if type(node) is int:
            return d[node],d[node+1],0
        l,r,rf=node
        if rf:
            b=run(r);a=run(l)
        else:
            a=run(l);b=run(r)
        m,k,ls=a; k2,n,rs=b
        assert k==k2
        work+=m*k*n
        live+=m*n; peak=max(peak,live)
        live-=ls+rs
        return m,n,m*n
    run(tree)
    return work,peak


class LiveTests(unittest.TestCase):
    def test_exhaustive_schedule_optima(self):
        # Four matrices, 5 parenthesizations x 8 evaluation orders = 40.
        for d in product(range(1,4),repeat=5):
            candidates=[simulate(d,t) for t in schedules(0,3)]
            a=live_chain_plan(d,objective='work');b=live_chain_plan(d,objective='peak')
            self.assertEqual(a.multiplications,min(x[0] for x in candidates))
            self.assertEqual(b.peak_live_entries,min(x[1] for x in candidates))
            for p in (a,b):
                self.assertEqual(simulate(d,p.schedule),(p.multiplications,p.peak_live_entries))
            self.assertEqual(b,live_chain_plan(d,objective='peak',max_live_entries=b.peak_live_entries))
            with self.assertRaises(ValueError):
                live_chain_plan(d,objective='peak',max_live_entries=b.peak_live_entries-1)

    def test_tradeoff_and_limits(self):
        d=(1,1,1,2,2)
        a=live_chain_plan(d,objective='work');b=live_chain_plan(d,objective='peak')
        self.assertEqual((a.multiplications,a.peak_live_entries),(7,13))
        self.assertEqual((b.multiplications,b.peak_live_entries),(8,12))
        with self.assertRaises(ValueError):live_chain_plan(d,objective='work',max_live_entries=12)
        self.assertEqual(live_chain_plan(d,objective='peak',max_live_entries=12),b)
        for dims in ([],[1],[1,0],[1,True],[1000,1000],[1,100000,1]):
            with self.assertRaises((ValueError,TypeError)):live_chain_plan(dims)
        with self.assertRaises(ValueError):live_chain_plan(d,objective='both')
        with self.assertRaises(ValueError):live_chain_plan(d,max_live_entries=MAX_LIVE_ENTRIES+1)
        a=[[Fraction(1,3),2]]
        self.assertEqual(execute_live_chain([a],max_live_entries=2,max_multiplications=0)[0],a)
        with self.assertRaises(ValueError):execute_live_chain([a],max_live_entries=1)
        with self.assertRaises(ValueError):execute_live_chain([[[1,2]],[[1],[2]]],max_multiplications=1)

    def test_right_first_schedule(self):
        # A right subtree may have the larger temporary requirement. Find a
        # deterministic witness where right-first reduces a root peak.
        rng=random.Random(589)
        for _ in range(500):
            d=tuple(rng.randrange(1,25) for _ in range(8))
            p=live_chain_plan(d,objective='work')
            if p.schedule[-1]==1:
                left,right,_=p.schedule
                self.assertLess(simulate(d,p.schedule)[1],simulate(d,(left,right,0))[1])
                return
        self.fail('expected a right-first witness')


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class NativeLiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])

    def test_native_live_plan_and_caps(self):
        for d in product(range(1,4),repeat=5):
            for mode in ('work','peak'):
                p=live_chain_plan(d,objective=mode)
                self.assertEqual(self.engine.live_chain_plan(d,objective=mode),p)
                self.assertEqual(self.engine.live_chain_plan(d,objective=mode,max_live_entries=p.peak_live_entries),p)
                with self.assertRaises(ValueError):self.engine.live_chain_plan(d,objective=mode,max_live_entries=p.peak_live_entries-1)
        for mode in ('work','peak'):
            self.assertEqual(self.engine.live_chain_plan([1]*129,objective=mode),live_chain_plan([1]*129,objective=mode))

    def test_native_chain_exact_and_single_call(self):
        rng=random.Random(884)
        for _ in range(100):
            d=[rng.randrange(1,6) for _ in range(rng.randrange(2,8))]
            matrices=[[[Fraction(rng.randrange(-7,8),rng.randrange(1,8)) for _ in range(n)] for _ in range(m)] for m,n in zip(d,d[1:])]
            for mode in ('work','peak'):
                actual,p=self.engine.execute_live_chain(matrices,objective=mode)
                self.assertEqual((actual,p),execute_live_chain(matrices,objective=mode))
                self.assertEqual(actual,execute_chain(matrices)[0])
                self.assertEqual((actual,p),self.engine.execute_live_chain(matrices,objective=mode,max_live_entries=p.peak_live_entries,max_multiplications=p.multiplications))
        # Python per-node matmul must not be used by native chain execution.
        from unittest.mock import patch
        with patch.object(NativeEngine,'matmul',side_effect=AssertionError('Python orchestration used')):
            self.assertEqual(self.engine.execute_chain([[[2]],[[3]],[[4]]])[0],[[24]])
        with self.assertRaises(ValueError):self.engine.execute_live_chain([[[2**4095]],[[2]]])
        with self.assertRaises(ValueError):self.engine.execute_live_chain([[[1,2]],[[1],[2]]],max_multiplications=1)
        with self.assertRaises(ValueError):self.engine.execute_live_chain([[[1,2]],[[1],[2]]],max_live_entries=4)
