import unittest
from fractions import Fraction
import struct
import numpy as np
from benchmarks.artcog_lossless import pack_words, unpack_words, exact_dot_integers
from benchmarks.artcog_streamed_dot import streamed_exact_matvec, streamed_exact_batch, round_once_binary64

class StreamedTests(unittest.TestCase):
    def test_exact_parity_across_blocks_and_rows(self):
        rng=np.random.default_rng(42)
        for rows,cols in ((1,9001),(9,1023),(55,37),(31,256)):
            # Finite BF16 words with varied mantissas and signs.
            x=rng.integers(0,65536,(rows,cols),dtype=np.uint16)
            x=np.where(((x>>7)&255)==255,x&0xff7f,x).astype(np.uint16)
            v=x[0].copy()
            packed=pack_words(x)
            expected=[exact_dot_integers(row,v)[0] for row in unpack_words(packed)]
            self.assertEqual(streamed_exact_matvec(packed,v),(expected,-266))
    def test_canonical_zero_and_repeated_values(self):
        x=np.tile(np.array([0,32768,0x3f80],dtype=np.uint16),(2000,1))
        v=np.array([0x3f80,0x3f80,0x3f80],dtype=np.uint16)
        self.assertEqual(streamed_exact_matvec(pack_words(x),v)[0],[1<<266]*2000)
    def test_batch_invariance_and_round_once(self):
        rng=np.random.default_rng(2512)
        x=rng.integers(0,65536,(13,551),dtype=np.uint16)
        x=np.where(((x>>7)&255)==255,x&0xff7f,x).astype(np.uint16)
        p=pack_words(x);v=x[:4]
        batch,scale=streamed_exact_batch(p,v)
        self.assertEqual(scale,-266)
        for i in range(len(v)):
            self.assertEqual(batch[i],streamed_exact_matvec(p,v[i])[0])
            for total in batch[i]:
                actual=round_once_binary64(total)
                expected=float(Fraction(total,1<<266))
                self.assertEqual(struct.pack(">d",actual),struct.pack(">d",expected))
        reversed_batch,_=streamed_exact_batch(p,v[::-1])
        self.assertEqual(reversed_batch,batch[::-1])

    def test_invalid_records(self):
        x=np.zeros((100,100),dtype=np.uint16)
        v=np.zeros(100,dtype=np.uint16)
        p=pack_words(x)
        for bad in (p[:-1],p+b"x",pack_words(x.reshape(-1)),bytes(p[:30])+bytes([p[30]^1])+p[31:]):
            with self.assertRaises(ValueError):streamed_exact_matvec(bad,v)
        with self.assertRaises(ValueError):streamed_exact_matvec(p,v[:-1])
        v[0]=0x7f80
        with self.assertRaises(ValueError):streamed_exact_matvec(p,v)

if __name__=="__main__":
    unittest.main()
