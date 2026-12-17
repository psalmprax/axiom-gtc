import unittest
import numpy as np
from axiom_gtc.integer_convolution import convolve,toeplitz,circulant
class IntegerConvolutionTests(unittest.TestCase):
    def test_exact_convolution(self):
        r=np.random.default_rng(42)
        for n,o in ((1,1),(17,31),(64,64),(127,65),(256,256)):
            x=r.integers(-32768,32768,(9,n),dtype=np.int64);k=r.integers(-128,128,n+o-1,dtype=np.int64)
            i,j=np.indices((o,n));np.testing.assert_array_equal(toeplitz(x,k,o),x@k[i-j+n-1].T)
            k=k[:n];i,j=np.indices((n,n));np.testing.assert_array_equal(circulant(x,k),x@k[(i-j)%n].T)
        with self.assertRaises(ValueError):convolve(np.array([[32768]],np.int64),np.array([1],np.int64))
