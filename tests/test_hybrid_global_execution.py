import unittest
import numpy as np
from axiom_gtc.global_execution import select_global
class GlobalExecutionTests(unittest.TestCase):
    def test_independent_selection(self):
        rng=np.random.default_rng(42);rows=rng.integers(-10,11,(8,128),dtype=np.int8);w=rows[rng.integers(0,8,129)]
        a=rng.integers(-32768,32768,(4,128),dtype=np.int16);b=rng.integers(-32768,32768,(5,128),dtype=np.int16)
        p=select_global(w,a,b,max_bytes=2000,rounds=2)
        self.assertLessEqual(p.bytes,2000)
        np.testing.assert_array_equal(p.apply(b),b.astype(np.int64)@w.astype(np.int64).T)
        self.assertGreater(p.holdout_ns,0)
        with self.assertRaises(ValueError):select_global(w,a,a)
        with self.assertRaises(ValueError):select_global(w,a,a[::-1].copy())
        with self.assertRaises(ValueError):select_global(w,a,b[:1]*0+a[:1])
        with self.assertRaises(ValueError):select_global(w,a,b,max_bytes=1)
