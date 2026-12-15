import ctypes as C
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from axiom_gtc import NativeEngine, IsolatedNativeEngine, PlannerSearchLimit


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class NativePlannerLimitsTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ['GTC_NATIVE_LIBRARY']
        self.large = NativeEngine(self.lib)

    def test_candidate_exact_boundary_and_recovery(self):
        small = NativeEngine(self.lib, max_planner_candidates=1)
        self.assertEqual(small.live_chain_plan([1,1,1]).multiplications, 1)
        with self.assertRaises(PlannerSearchLimit):
            small.live_chain_plan([1,1,1,1])
        with self.assertRaises(PlannerSearchLimit):
            small.execute_live_chain([[[1]],[[2]],[[3]]])
        self.assertEqual(self.large.live_chain_plan([1,1,1,1]).multiplications, 2)
        self.assertEqual(small.live_chain_plan([1,1,1]).multiplications, 1)
        with self.assertRaises(ValueError) as err:
            self.large.live_chain_plan([1,1,1,1],max_live_entries=3)
        self.assertNotIsInstance(err.exception,PlannerSearchLimit)

    def test_state_budget_counts_leaves_and_retained_states(self):
        one = NativeEngine(self.lib,max_planner_states=1)
        self.assertEqual(one.live_chain_plan([1,1]).multiplications,0)
        with self.assertRaises(PlannerSearchLimit):
            one.live_chain_plan([1,1,1])
        three = NativeEngine(self.lib,max_planner_states=3)
        self.assertEqual(three.live_chain_plan([1,1,1]).multiplications,1)
        with self.assertRaises(PlannerSearchLimit):
            three.live_chain_plan([1,1,1,1])
        self.assertEqual(three.live_chain_plan([1,1,1,1],objective='work').multiplications,2)

    def test_limits_restored_and_concurrent(self):
        small = NativeEngine(self.lib,max_planner_candidates=1)
        lib=self.large._lib
        previous=lib.gtc_exchange_candidate_limit(1)
        try:
            self.assertEqual(self.large.live_chain_plan([1,1,1,1]).multiplications,2)
            dims=(C.c_size_t*4)(1,1,1,1)
            out=C.c_void_p()
            self.assertEqual(lib.gtc_chain_live_plan(dims,4,2,10,C.byref(out)),3)
            self.assertFalse(out.value)
        finally:
            lib.gtc_exchange_candidate_limit(previous)
        def run(i):
            if i%2:
                with self.assertRaises(PlannerSearchLimit): small.live_chain_plan([1,1,1,1])
            else:
                self.assertEqual(self.large.live_chain_plan([1,1,1,1]).multiplications,2)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(run,range(128)))

    def test_invalid_configuration(self):
        for name,cap in [('max_planner_candidates',2_000_000),('max_planner_states',100_000)]:
            for bad in (0,-1,cap+1,True,1.5):
                with self.assertRaises((ValueError,TypeError)):
                    NativeEngine(self.lib,**{name:bad})

    @unittest.skipUnless(sys.platform.startswith('linux'),'Linux required')
    def test_isolated_worker_exhaustion(self):
        small=IsolatedNativeEngine(self.lib,max_planner_candidates=1)
        with self.assertRaises(PlannerSearchLimit): small.live_chain_plan([1,1,1,1])
        with self.assertRaises(PlannerSearchLimit): small.execute_live_chain([[[1]],[[2]],[[3]]])
        self.assertEqual(small.live_chain_plan([1,1,1]).multiplications,1)
        state=IsolatedNativeEngine(self.lib,max_planner_states=1)
        with self.assertRaises(PlannerSearchLimit): state.live_chain_plan([1,1,1])
        self.assertEqual(state.live_chain_plan([1,1]).multiplications,0)
