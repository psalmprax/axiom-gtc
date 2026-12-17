import unittest
import numpy as np
from axiom_gtc.tiled_structure import discover_tiled,verify_tiled
class TiledDiscoveryTests(unittest.TestCase):
    def test_large_heterogeneous(self):
        r=np.random.default_rng(42);n=256;t=64;w=np.zeros((257,n),np.int8);i,j=np.indices((t,t))
        for a in range(0,256,t):
            for b in range(0,n,t):
                if (a+b)//t%3==0:w[a:a+t,b:b+t]=r.integers(-4,5,t,dtype=np.int8)[(i-j)%t]
                elif (a+b)//t%3==1:w[a:a+t,b:b+t]=(r.integers(-2,3,(t,3),dtype=np.int16)@r.integers(-2,3,(3,t),dtype=np.int16)).astype(np.int8)
                else:w[a:a+t,b:b+t]=r.integers(-2,3,(t,t),dtype=np.int8)
        p=discover_tiled(w);self.assertTrue(verify_tiled(p,w));self.assertLess(p.bytes,w.nbytes)
        x=r.integers(-32768,32768,(7,n),dtype=np.int16)
        np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
        np.testing.assert_array_equal(p.apply(x,convolution='ntt'),x.astype(np.int64)@w.astype(np.int64).T)
        w[0,0]^=1;self.assertFalse(verify_tiled(p,w))
