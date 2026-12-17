import unittest
import numpy as np
from axiom_gtc.global_structure import discover_global,discover_global_rank,verify_global,GlobalRank
class GlobalStructureTests(unittest.TestCase):
    def test_cross_boundary_rank(self):
        rng=np.random.default_rng(77);a=rng.integers(-2,3,(513,3),dtype=np.int16);b=rng.integers(-2,3,(3,259),dtype=np.int16)
        a[:3]=np.eye(3,dtype=np.int16)*2;b[:,:3]=np.eye(3,dtype=np.int16)*3
        w=(a@b).astype(np.int8);p=discover_global(w)
        self.assertIsInstance(p,GlobalRank);self.assertTrue(verify_global(p,w))
        self.assertLess(p.bytes,w.nbytes//10);self.assertFalse(p.left.flags.writeable)
        x=rng.integers(-32768,32768,(5,259),dtype=np.int16)
        np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
        w[200,140]^=1;self.assertFalse(verify_global(p,w))
    def test_high_rank_rejected(self):
        w=np.eye(129,dtype=np.int8);self.assertIsNone(discover_global_rank(w))
    def test_fractional_coefficients(self):
        rng=np.random.default_rng(11);a=rng.integers(-3,4,(129,2),dtype=np.int16);b=rng.integers(-3,4,(2,257),dtype=np.int16)
        a[:2]=np.array([[2,1],[1,2]],np.int16);b[:,:2]=np.eye(2,dtype=np.int16)*2
        w=(a@b).astype(np.int8);p=discover_global_rank(w)
        self.assertIsNotNone(p);self.assertTrue(verify_global(p,w))
        x=rng.integers(-32768,32768,(4,257),dtype=np.int16)
        np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)

    def test_global_convolution_patterns(self):
        from axiom_gtc.global_structure import discover_global_convolution,verify_convolution
        rng=np.random.default_rng(42)
        for o,n,circular in ((513,1023,False),(1024,1024,True)):
            k=rng.integers(-128,128,n if circular else n+o-1,dtype=np.int8)
            i,j=np.indices((o,n));w=k[(i-j)%n if circular else i-j+n-1]
            p=discover_global_convolution(w);self.assertIsNotNone(p)
            self.assertTrue(verify_convolution(p,w))
            self.assertLess(p.bytes,w.nbytes//100)
            for x in (rng.integers(-8,9,(3,n),dtype=np.int16),rng.integers(-32768,32768,(3,n),dtype=np.int16)):
                np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
            w[50,71]^=1;self.assertFalse(verify_convolution(p,w))

    def test_global_kronecker(self):
        from axiom_gtc.global_structure import discover_global_kronecker,verify_kronecker
        rng=np.random.default_rng(42)
        a=rng.integers(-4,5,(16,32),dtype=np.int16);b=rng.integers(-4,5,(32,16),dtype=np.int16)
        w=np.kron(a,b).astype(np.int8);p=discover_global_kronecker(w)
        self.assertIsNotNone(p);self.assertTrue(verify_kronecker(p,w));self.assertLess(p.bytes,w.nbytes//50)
        x=rng.integers(-32768,32768,(4,w.shape[1]),dtype=np.int16)
        np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
        w[100,200]^=1;self.assertFalse(verify_kronecker(p,w))

    def test_global_row_dictionary(self):
        from axiom_gtc.global_structure import discover_global_dictionary,verify_dictionary
        rng=np.random.default_rng(42);rows=rng.integers(-128,128,(17,256),dtype=np.int8);ids=rng.integers(0,17,513)
        w=rows[ids];p=discover_global_dictionary(w);self.assertIsNotNone(p)
        self.assertTrue(verify_dictionary(p,w));self.assertLess(p.bytes,w.nbytes//10)
        x=rng.integers(-32768,32768,(7,256),dtype=np.int16)
        np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
        w[100,200]^=1;self.assertFalse(verify_dictionary(p,w))

    def test_scaled_dictionary_exact_and_signed_extremes(self):
        from axiom_gtc.global_structure import discover_scaled_dictionary,verify_scaled_dictionary
        rng=np.random.default_rng(42)
        basis=rng.integers(-4,5,(19,256),dtype=np.int16)
        basis[:,0]=1
        ids=np.arange(513)%19;scales=rng.integers(-31,32,513,dtype=np.int16)
        w=(basis[ids]*scales[:,None]).astype(np.int8)
        w[0]=0;w[1]=0;w[1,0]=-128;w[1,1]=1
        p=discover_scaled_dictionary(w);self.assertIsNotNone(p)
        self.assertTrue(verify_scaled_dictionary(p,w));self.assertLess(p.bytes,w.nbytes//8)
        self.assertFalse(p.rows.flags.writeable)
        x=rng.integers(-32768,32768,(7,256),dtype=np.int16)
        np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
        w[100,200]^=1;self.assertFalse(verify_scaled_dictionary(p,w))

    def test_scaled_dictionary_block_boundaries_and_noncontiguous_input(self):
        from axiom_gtc.global_structure import discover_scaled_dictionary,verify_scaled_dictionary
        rng=np.random.default_rng(42)
        w=np.zeros((257,258),dtype=np.int8)[:,::2]
        for j in range(len(w)):
            if j%4==0:w[j,1:3]=[-128,1]
            elif j%4==1:w[j,1:3]=[126,-63]
            elif j%4==2:w[j,1:3]=[-2,1]
        p=discover_scaled_dictionary(w)
        self.assertTrue(verify_scaled_dictionary(p,w));self.assertEqual(len(p.rows),3)
        self.assertEqual(p.scale[1],63);self.assertEqual(p.scale[2],-1);self.assertEqual(p.scale[3],0)
        x=rng.integers(-32768,32768,(4,w.shape[1]),dtype=np.int16)
        np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
