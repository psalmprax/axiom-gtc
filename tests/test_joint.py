"""Independent exhaustive schedules versus the bounded Pareto planner."""
import os
import random
import unittest
from itertools import product
from unittest.mock import patch
from fractions import Fraction
from axiom_gtc import NativeEngine, live_chain_plan, execute_live_chain, execute_chain
from test_live import schedules, simulate


class JointTests(unittest.TestCase):
    def test_reference_all_distinct_caps(self):
        for d in product(range(1,4),repeat=5):
            candidates = [simulate(d,t) for t in schedules(0,3)]
            caps = sorted({p for _,p in candidates})
            for cap in caps:
                expected = min((w,p) for w,p in candidates if p<=cap)
                plan = live_chain_plan(d,max_live_entries=cap)
                self.assertEqual((plan.multiplications,plan.peak_live_entries),expected)
                self.assertEqual(simulate(d,plan.schedule),expected)
            with self.assertRaises(ValueError):
                live_chain_plan(d,max_live_entries=caps[0]-1)

    def test_old_tie_and_real_tradeoff(self):
        d=[1,1,1,2,2]
        plan=live_chain_plan(d,max_live_entries=12)
        self.assertEqual((plan.multiplications,plan.peak_live_entries),(7,12))
        for cap,expected in [(15,(10,15)),(16,(9,16))]:
            p=live_chain_plan([1,1,1,3,2],max_live_entries=cap)
            self.assertEqual((p.multiplications,p.peak_live_entries),expected)

    def test_search_budget_not_approximate(self):
        with patch('axiom_gtc.live.MAX_JOINT_CANDIDATES',0):
            with self.assertRaisesRegex(ValueError,'search budget'):
                live_chain_plan([2,2,2])
        with patch('axiom_gtc.live.MAX_JOINT_STATES',2):
            with self.assertRaisesRegex(ValueError,'state budget'):
                live_chain_plan([2,2,2])

    def test_large_intermediate_and_single_leaf(self):
        # AB would have 250,000 entries, but BC has only one.
        p=live_chain_plan([500,1,500,1])
        self.assertEqual(p.tree,(0,(1,2)))
        self.assertEqual(p.multiplications,1000)
        self.assertEqual(live_chain_plan([2,3],max_live_entries=6).schedule,0)
        self.assertEqual(execute_live_chain([[[1]]],max_multiplications=0)[0],[[1]])


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class NativeJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])

    def test_all_distinct_caps_and_schedules(self):
        for d in product(range(1,4),repeat=5):
            candidates=[simulate(d,t) for t in schedules(0,3)]
            caps=sorted({p for _,p in candidates})
            for cap in caps:
                plan=self.engine.live_chain_plan(d,max_live_entries=cap)
                self.assertEqual(plan,live_chain_plan(d,max_live_entries=cap))
                self.assertEqual(simulate(d,plan.schedule),min((w,p) for w,p in candidates if p<=cap))
            with self.assertRaises(ValueError):
                self.engine.live_chain_plan(d,max_live_entries=caps[0]-1)
        self.assertEqual(self.engine.live_chain_plan([1]*129),live_chain_plan([1]*129))
        self.assertEqual(self.engine.live_chain_plan([500,1,500,1]),live_chain_plan([500,1,500,1]))

    def test_random_larger_and_exact_execution(self):
        rng=random.Random(5829)
        for _ in range(50):
            d=[rng.randrange(1,9) for _ in range(7)]
            candidates=[simulate(d,t) for t in schedules(0,5)]
            cap=rng.choice(sorted({p for _,p in candidates}))
            w,p=min((w,p) for w,p in candidates if p<=cap)
            matrices=[[[Fraction(rng.randrange(-4,5),rng.randrange(1,5)) for _ in range(n)] for _ in range(m)] for m,n in zip(d,d[1:])]
            result,plan=self.engine.execute_live_chain(matrices,max_live_entries=cap,max_multiplications=w)
            self.assertEqual((plan.multiplications,plan.peak_live_entries),(w,p))
            self.assertEqual(result,execute_chain(matrices)[0])
            self.assertEqual((result,plan),execute_live_chain(matrices,max_live_entries=cap,max_multiplications=w))
            with self.assertRaises(ValueError):
                self.engine.execute_live_chain(matrices,max_live_entries=cap,max_multiplications=w-1)

    def test_isolated_default_joint(self):
        from axiom_gtc import IsolatedNativeEngine
        engine=IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        d=[1,1,1,2,2]
        p=engine.live_chain_plan(d,max_live_entries=12)
        self.assertEqual((p.multiplications,p.peak_live_entries),(7,12))
        matrices=[[[1]*n for _ in range(m)] for m,n in zip(d,d[1:])]
        self.assertEqual(engine.execute_live_chain(matrices,max_live_entries=12,max_multiplications=7),self.engine.execute_live_chain(matrices,max_live_entries=12,max_multiplications=7))
