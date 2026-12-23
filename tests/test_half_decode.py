from unittest.mock import patch
from dataclasses import replace
import unittest
import numpy as np
from axiom_gtc.half_decode import HalfDecode,choose
from axiom_gtc.guarded_projection import Evidence


class Half(unittest.TestCase):
    def test_native_tails(self):
        rng=np.random.default_rng(16)
        for n in (1,7,15,16,63,64,65,257,1027):
            w=rng.normal(size=(31,n)).astype('f')/8
            x=rng.normal(size=n).astype('f')
            try:
                k=HalfDecode(w)
            except (RuntimeError,FileNotFoundError) as e:
                self.skipTest(str(e))
            self.assertEqual(k.nbytes,w.nbytes//2)
            want=w.astype('e').astype('f')@x
            np.testing.assert_allclose(k(x),want,atol=5e-6,rtol=5e-6)
            # Strided input can be copied safely. Weight shape is fixed.
            np.testing.assert_allclose(k(np.repeat(x,2)[::2]),want,atol=5e-6,rtol=5e-6)
            with self.assertRaises(ValueError):
                k(np.full(n,np.nan,dtype='f'))

    def test_admission(self):
        g=np.random.default_rng(123)
        w=g.normal(size=(32,8)).astype('f')
        def batch():
            return (g.normal(size=(15,8)).astype('f'),g.integers(32,size=15))
        a,b={k:batch() for k in ('a','b')},{k:batch() for k in ('c','d')}
        ev=Evidence(('cpu-fp16',w.shape),'synthetic',(2.,)*15,(1.,)*15,1.,0.,w.nbytes//2)
        with patch('axiom_gtc.half_decode.HalfDecode',return_value=object()),patch(
                'axiom_gtc.half_decode.evaluate',side_effect=[ev,ev,ev,replace(ev,agreement=.97)]):
            k,r=choose(w,a,b)
            self.assertIsNone(k)
            self.assertEqual(r['status'],'dense')
        with self.assertRaises(ValueError):
            choose(w,a,a)
        with patch('axiom_gtc.half_decode.HalfDecode',side_effect=RuntimeError('unsupported')):
            self.assertEqual(choose(w,a,b)[1]['status'],'unavailable')
