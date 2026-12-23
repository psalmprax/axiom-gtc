import unittest
from unittest.mock import patch
import numpy as np
from axiom_gtc.packed_network import PackedNetwork,select,dense
from axiom_gtc.half_decode import HalfDecode

class NetworkTests(unittest.TestCase):
    def test_composed_reference(self):
        rng=np.random.default_rng(42)
        w=tuple(rng.normal(size=s).astype('f')/8 for s in ((37,33),(19,37),(31,19)))
        x=rng.normal(size=33).astype('f')
        try: p=PackedNetwork(tuple(HalfDecode(q) for q in w))
        except (RuntimeError,FileNotFoundError) as e: self.skipTest(str(e))
        exact=tuple(q.astype('e').astype('f') for q in w)
        np.testing.assert_allclose(p(x),dense(exact,x),atol=5e-6,rtol=5e-6)
        self.assertEqual(p.nbytes,sum(q.nbytes for q in w)//2)
    def test_admission_checks(self):
        rng=np.random.default_rng(81)
        w=tuple(rng.normal(size=s).astype('f') for s in ((5,4),(3,5)))
        def bank():
            return {k:(rng.normal(size=(15,4)).astype('f'),rng.integers(0,3,15)) for k in ('a','b')}
        a,b=bank(),bank()
        with self.assertRaises(ValueError): select(w,a,a)
        with patch('axiom_gtc.packed_network.HalfDecode',side_effect=RuntimeError('unsupported')):
            self.assertEqual(select(w,a,b)[1]['status'],'unavailable')
        with self.assertRaises(ValueError):select(w[::-1],a,b)
