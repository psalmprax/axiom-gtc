import unittest
try:
    import numpy as np
except ImportError:
    np=None
from axiom_gtc.neural_arithmetic import sparse_conv1d

@unittest.skipIf(np is None,'optional numpy not installed')
class NeuralArithmeticTests(unittest.TestCase):
    def test_exact_convolution(self):
        r=np.random.default_rng(631)
        for i in range(100):
            n=int(r.integers(1,80));m=int(r.integers(1,40))
            a=r.integers(-127,128,n,dtype=np.int64);b=r.integers(-127,128,m,dtype=np.int64)
            b[r.random(m)<.7]=0
            self.assertTrue(np.array_equal(sparse_conv1d(a,b),np.convolve(a,b)))
        a=np.array([-(2**63)],dtype=np.int64)
        with self.assertRaises(ValueError):sparse_conv1d(a,np.array([-1],dtype=np.int64))
        self.assertEqual(sparse_conv1d(a,np.array([0],dtype=np.int64)).tolist(),[0])
        with self.assertRaises(ValueError):sparse_conv1d(np.ones(1,dtype=np.int64),np.ones(257,dtype=np.int64))
        with self.assertRaises(TypeError):sparse_conv1d(np.ones(1),np.ones(1))
