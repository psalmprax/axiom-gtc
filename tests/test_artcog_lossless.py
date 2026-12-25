import unittest
import numpy as np
from fractions import Fraction
from benchmarks.artcog_lossless import pack_words, unpack_words, exact_dot_integers

class Lossless(unittest.TestCase):
    def test_all_words(self):
        a=np.arange(65536,dtype=np.uint16).reshape(256,256)
        self.assertTrue(np.array_equal(a,unpack_words(pack_words(a))))
    def test_shapes_and_payloads(self):
        for a in [np.array(0xffff,dtype=np.uint16),np.empty((2,0),dtype=np.uint16),
                  np.array([0,0x8000,0x7f81,0x7fff,0xff81],dtype=np.uint16),
                  np.arange(4097,dtype=np.uint16),np.zeros((2,3),dtype=">u2")]:
            b=unpack_words(pack_words(a))
            self.assertEqual(a.shape,b.shape)
            self.assertTrue(np.array_equal(a,b))
    def test_dictionary_raw_and_corruption(self):
        a=np.arange(4096,dtype=np.uint16)*16
        p=pack_words(a)
        self.assertEqual(p[9],0)
        a=np.zeros(4097,dtype=np.uint16);a[-2]=17
        p=pack_words(a)
        self.assertEqual(p[9],1)
        self.assertLess(len(p),a.nbytes)
        for data in [p[:-1],p+b"x",p[:20]+bytes([p[20]^1])+p[21:]]:
            with self.assertRaises(ValueError):unpack_words(data)
        with self.assertRaises(ValueError):unpack_words(p,max_words=4096)
    def test_exponent_mode(self):
        rng=np.random.default_rng(42)
        a=((rng.integers(118,130,4097,dtype=np.uint16)<<7) |
           rng.integers(0,128,4097,dtype=np.uint16) | (rng.integers(0,2,4097,dtype=np.uint16)<<15))
        a[17]=0xffff
        p=pack_words(a)
        self.assertEqual(p[9],2)
        self.assertTrue(np.array_equal(a,unpack_words(p)))
        bad=bytearray(p);bad[30]^=1
        with self.assertRaises(ValueError):unpack_words(bad)
    def test_bad_types(self):
        with self.assertRaises(ValueError):pack_words(np.ones(7,dtype=np.float16))
    def test_exact_finite_dot(self):
        rng=np.random.default_rng(42)
        def ref(v):
            e=(v>>7)&255;m=v&127
            return (-1 if v>>15 else 1)*Fraction(m+(128 if e else 0),128)*Fraction(2)**((e or 1)-127)
        for _ in range(32):
            a=rng.integers(0,65536,65,dtype=np.uint16);b=rng.integers(0,65536,65,dtype=np.uint16)
            a[(a&0x7f80)==0x7f80]=0;b[(b&0x7f80)==0x7f80]=0
            acc,p=exact_dot_integers(a,b)
            self.assertEqual(Fraction(acc)*Fraction(2)**p,sum(ref(int(x))*ref(int(y)) for x,y in zip(a,b)))
        with self.assertRaises(ValueError):exact_dot_integers(np.array([0x7f80],dtype=np.uint16),np.array([0],dtype=np.uint16))
