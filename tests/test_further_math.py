import unittest
from dataclasses import replace
import numpy as np
from axiom_gtc.butterfly import discover_butterfly
from axiom_gtc.mps import MatrixProductState

class FurtherMath(unittest.TestCase):
    def test_butterfly(self):
        n=64;rng=np.random.default_rng(16);a=rng.choice([-1,1],n);b=rng.choice([-1,1],n)
        w=np.array([[a[i]*b[j]*(-1 if (i&j).bit_count()%2 else 1) for j in range(n)] for i in range(n)],np.int8)
        p=discover_butterfly(w);self.assertIsNotNone(p);self.assertTrue(p.verify(w))
        x=rng.integers(-127,128,n).tolist();self.assertEqual(p.apply(x),tuple(map(int,w.astype(np.int64)@x)));self.assertEqual(p.addition_count,384)
        w[2,3]*=-1;self.assertIsNone(discover_butterfly(w))
    def test_mps(self):
        h=np.array([[1,1],[1,-1]],dtype=np.complex128)/np.sqrt(2);cx=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],dtype=np.complex128)
        q=MatrixProductState(8,max_bond=2).one(0,h)
        for i in range(7):q.two(i,cx)
        expected=np.zeros(256,np.complex128);expected[0]=expected[-1]=1/np.sqrt(2)
        np.testing.assert_allclose(q.statevector(),expected,atol=1e-12,rtol=1e-12);self.assertAlmostEqual(q.norm_squared(),1.);self.assertEqual(q.max_actual_bond,2)
        q=MatrixProductState(2,max_bond=1).one(0,h).two(0,cx)
        self.assertAlmostEqual(q.discarded_norm_sum,1/np.sqrt(2));self.assertAlmostEqual(q.norm_squared(),.5)
        rng=np.random.default_rng(62);q=MatrixProductState(4,max_bond=8);dense=np.zeros(16,np.complex128);dense[0]=1
        for i in (0,1,2,1,0,2):
            z=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4));u,_=np.linalg.qr(z)
            q.two(i,u);full=np.kron(np.kron(np.eye(2**i),u),np.eye(2**(2-i)));dense=full@dense
        np.testing.assert_allclose(q.statevector(),dense,atol=1e-12,rtol=1e-12)
