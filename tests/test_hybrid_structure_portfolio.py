import unittest
import numpy as np
from axiom_gtc.structure_portfolio import discover,verify,discover_recurrence,recurrence_apply
class StructurePortfolioTests(unittest.TestCase):
    def test_exact_routes(self):
        rng=np.random.default_rng(42);n=32;i,j=np.indices((n,n))
        cases=[(rng.integers(-4,5,2*n-1,dtype=np.int8)[i-j+n-1],'toeplitz'),
               (rng.integers(-4,5,n,dtype=np.int8)[(i-j)%n],'circulant'),
               (np.array([[(-1)**((a&b).bit_count()) for b in range(n)] for a in range(n)],np.int8),'hadamard'),
               (np.kron(rng.integers(-2,3,(8,8),dtype=np.int8),rng.integers(-2,3,(4,4),dtype=np.int8)),'kron')]
        for w,kind in cases:
            p=discover(w,depth=0);self.assertEqual(p.kind,kind);self.assertTrue(verify(p,w))
            x=rng.integers(-32768,32767,(7,n),dtype=np.int16)
            np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
            self.assertLess(p.bytes,w.nbytes)
    def test_sparse_residual(self):
        a=np.arange(32,dtype=np.int8)%7;b=np.arange(32,dtype=np.int8)%5
        w=a[:,None]*b[None,:];w[7,8]+=1;p=discover(w,depth=0)
        self.assertEqual(p.kind,'rank1_sparse');self.assertTrue(verify(p,w))
        x=np.ones((3,32),np.int16);np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
    def test_recurrence(self):
        x=recurrence_apply((1,1),(0,1),20)
        self.assertEqual(discover_recurrence(x),(1,1));self.assertIsNone(discover_recurrence(x[:-1]+(7,)))

    def test_exact_multirank(self):
        r=np.random.default_rng(77);a=r.integers(-2,3,(64,3),dtype=np.int16);b=r.integers(-2,3,(3,64),dtype=np.int16)
        # Ensure independent unit pivots; rational coefficients can be fractional.
        a[:3]=np.eye(3,dtype=np.int16)*2;b[:,:3]=np.eye(3,dtype=np.int16)*3
        w=(a@b).astype(np.int8);p=discover(w,depth=0)
        self.assertEqual(p.kind,'rational_low_rank');self.assertTrue(verify(p,w))
        x=r.integers(-32768,32768,(7,64),dtype=np.int16)
        np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
        self.assertLess(p.bytes,w.nbytes)
