import ctypes as C
import os
from random import Random
import unittest

from axiom_gtc import (NativeEngine, prepare_binary_dot_operand, prepare_compact_dot_operand,
                       prepare_sparse_dot_operand)
from axiom_gtc.native import NativeInputLimit, NativeOutputLimit


class CompactPreparationTests(unittest.TestCase):
    def test_sparse_dense_producers_have_same_bytes(self):
        actual = prepare_compact_dot_operand((0,-1,0,257))
        sparse = prepare_sparse_dot_operand(4, ((1,-1),(3,257)))
        self.assertEqual(actual,sparse)
        self.assertEqual((actual.nonzeros,actual.width,actual.packed_payload_bytes),(2,2,17))
        self.assertEqual(prepare_compact_dot_operand((-1,257)).packed_payload_bytes,9)
        zeros=prepare_sparse_dot_operand(100_000,(),max_packed_bytes=1)
        self.assertEqual((zeros.count,zeros.nonzeros,zeros.packed_payload_bytes),(100_000,0,1))
        with self.assertRaisesRegex(ValueError,'byte budget'):
            prepare_sparse_dot_operand(4,((1,-1),(3,257)),max_packed_bytes=16)

    def test_full_fast_path_matches_independent_entry_packer_and_caps(self):
        rng=Random(6012)
        for widths in ((1,6,16,128,129,257,4096),(31,31),(511,512,1024)):
            values=tuple((1<<max(0,w-1))*(-1 if rng.randrange(2) else 1) for w in widths)
            exact=prepare_sparse_dot_operand(len(values),tuple(enumerate(values)))
            self.assertEqual(prepare_compact_dot_operand(values,max_packed_bytes=exact.packed_payload_bytes),exact)
            with self.assertRaisesRegex(ValueError,'byte budget'):
                prepare_compact_dot_operand(values,max_packed_bytes=exact.packed_payload_bytes-1)
        class MustNotCompare:
            def __eq__(self, value):
                raise AssertionError('pack touched user equality')
        with self.assertRaises(TypeError):
            prepare_compact_dot_operand((0,MustNotCompare()))

    def test_bad_values_and_bounded_sparse_iterable(self):
        for v in (False,0.0,1.0):
            with self.assertRaises(TypeError):
                prepare_compact_dot_operand((v,))
        for entries in (((1,4),(1,3)),((3,4),),((0,0),),((0,1<<4096),),((True,2),)):
            with self.assertRaises(ValueError):
                prepare_sparse_dot_operand(3,entries)
        with self.assertRaises(TypeError):
            prepare_sparse_dot_operand(4,([1,2],))
        seen=[]
        def endless():
            for i in range(1000):
                seen.append(i)
                yield (i%2,4)
        with self.assertRaises(ValueError):
            prepare_sparse_dot_operand(2,endless())
        self.assertEqual(len(seen),3)


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library not configured')
class NativeCompactDotTests(unittest.TestCase):
    def setUp(self):
        self.lib=os.environ['GTC_NATIVE_LIBRARY']
        self.engine=NativeEngine(self.lib)
        if self.engine._dot_compact is None:
            self.skipTest('optional compact-dot symbol unavailable')

    def test_sparse_dense_and_asymmetric_exact_oracles(self):
        rng=Random(139009)
        for n in (1,9,83):
            for p,q in ((0,0),(0,10),(2,6),(10,4),(10,10)):
                for _ in range(6):
                    def signals(density):
                        return tuple((rng.randrange(1,1<<(1+rng.randrange(1900))) *
                                      (-1 if rng.randrange(2) else 1))
                                      if rng.randrange(10)<density else 0 for _ in range(n))
                    a,b=signals(p),signals(q)
                    cp=prepare_compact_dot_operand
                    want=sum(x*y for x,y in zip(a,b,strict=True))
                    self.assertEqual(self.engine.dot_compact(cp(a),cp(b)),want)
                    self.assertEqual(self.engine.dot_binary(prepare_binary_dot_operand(a),
                                                            prepare_binary_dot_operand(b)),want)

    def test_work_caps_bytes_and_cancellation(self):
        p=prepare_sparse_dot_operand
        wide=p(1,((0,-(1<<4095)),))
        self.assertEqual(self.engine.dot_compact(wide,p(1,((0,1),))),-(1<<4095))
        self.assertEqual(self.engine.dot_compact(wide,p(1,())),0)
        with self.assertRaises(ValueError):
            self.engine.dot_compact(wide,p(1,((0,2),)))
        with self.assertRaises(ValueError):
            # Disjoint support is still subject to the same global proof cap.
            self.engine.dot_compact(p(2,((0,1<<4095),)),p(2,((1,2),)))
        a,b=p(5,((1,3),(3,-4))),p(5,((1,3),(3,4)))
        self.assertEqual(self.engine.dot_compact(a,b,max_multiplications=5),-7)
        with self.assertRaises(ValueError):
            self.engine.dot_compact(a,b,max_multiplications=4)
        with self.assertRaises(ValueError):
            self.engine.dot_compact(a,p(6,()))
        limit=a.packed_payload_bytes+b.packed_payload_bytes
        self.assertEqual(NativeEngine(self.lib,max_input_bytes=limit).dot_compact(a,b),-7)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=limit-1).dot_compact(a,b)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).dot_compact(a,b)
        self.assertEqual(NativeEngine(self.lib,max_output_bytes=1).dot_compact(a,p(5,())),0)

    def test_malformed_late_unmatched_records_never_publish(self):
        p=prepare_sparse_dot_operand
        a,b=p(5,((1,3),)),p(5,((1,3),(4,7)))
        out=C.create_string_buffer(b'\x11'*8,8)
        fn=self.engine._dot_compact
        good=b._payload
        variants=[(good[:-1],b.nonzeros),(good+b'\x00',b.nonzeros),
                  (b'\x08'+good[1:],b.nonzeros),(b'\x06'+good[1:],b.nonzeros),
                  (good[:8]+b'\x01'+good[9:],b.nonzeros),  # duplicate second index
                  (good[:8]+b'\x05'+good[9:],b.nonzeros),  # out-of-range index
                  (good[:-1]+b'\x00',b.nonzeros),          # nonminimal zero magnitude
                  (good[:-3]+b'\x00\x80'+good[-1:],b.nonzeros),
                  (good,6)]
        for payload,nz in variants:
            n=C.c_size_t(999)
            self.assertEqual(fn(a._payload,a.packed_payload_bytes,a.width,a.nonzeros,
                                payload,len(payload),b.width,nz,5,5,out,len(out),C.byref(n)),1)
            self.assertEqual(n.value,0)
            self.assertEqual(out.raw,b'\x11'*8)
        self.assertEqual(self.engine.dot_compact(a,b),9)
