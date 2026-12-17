import ctypes as C
import os
from random import Random
import unittest

from axiom_gtc import BinaryDotOperand, NativeEngine, integer_dot, prepare_binary_dot_operand
from axiom_gtc.native import NativeInputLimit, NativeOutputLimit


class BinaryDotPreparationTests(unittest.TestCase):
    def test_exact_width_and_budget(self):
        a = prepare_binary_dot_operand(iter((0,-2,257)), max_packed_bytes=11)
        self.assertEqual((a.count, a.width, a.packed_payload_bytes), (3,2,11))
        with self.assertRaisesRegex(ValueError, 'byte budget'):
            prepare_binary_dot_operand((0,-2,257), max_packed_bytes=10)
        for data in ((True,), (1.0,)):
            with self.assertRaises(TypeError):
                prepare_binary_dot_operand(data)
        for data in ((), (1<<4096,)):
            with self.assertRaises(ValueError):
                prepare_binary_dot_operand(data)
        with self.assertRaises(ValueError):
            BinaryDotOperand(1,2,b'bad')
        with self.assertRaises(TypeError):
            BinaryDotOperand(1,1,bytearray(3))

    def test_preparation_does_not_consume_unbounded_iterable(self):
        visited = []
        def values():
            for i in range(1000):
                visited.append(i)
                yield 0
        with self.assertRaises(ValueError):
            prepare_binary_dot_operand(values(), max_packed_bytes=9)
        self.assertEqual(len(visited), 5)


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library not configured')
class NativeBinaryDotTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ['GTC_NATIVE_LIBRARY']
        self.engine = NativeEngine(self.lib)
        if self.engine._dot_binary is None:
            self.skipTest('optional binary-dot symbol unavailable')

    def test_signed_random_mixed_width_and_reuse(self):
        rng = Random(4003093)
        for al,bl in ((1,1),(31,31),(62,8),(63,100),(1024,751),(1900,1900),(3300,200)):
            a = tuple(rng.randrange(-(1<<al),1<<al) for _ in range(19))
            x = prepare_binary_dot_operand(a)
            for _ in range(8):
                b = tuple(rng.randrange(-(1<<bl),1<<bl) for _ in a)
                z = sum(i*j for i,j in zip(a,b,strict=True))
                self.assertEqual(self.engine.dot_binary(x,prepare_binary_dot_operand(b)),z)
                self.assertEqual(integer_dot(self.engine,a,b,domain='direct')[0],z)
        self.assertEqual(self.engine.dot_binary(prepare_binary_dot_operand((-7,7)),
                                               prepare_binary_dot_operand((3,3))),0)

    def test_boundary_and_strict_native_budgets(self):
        make = prepare_binary_dot_operand
        wide = make((-(1<<4095),))
        self.assertEqual(self.engine.dot_binary(wide,make((1,))),-(1<<4095))
        self.assertEqual(self.engine.dot_binary(wide,make((0,))),0)
        with self.assertRaises(ValueError):
            self.engine.dot_binary(wide,make((2,)))
        with self.assertRaises(ValueError):
            # Final sum would fit, but the certified direct-dot bound would not.
            self.engine.dot_binary(make((1<<4095,1<<4095)),make((1,-1)))
        x,y = make((1,-2)),make((10,-4))
        exact_bytes = x.packed_payload_bytes+y.packed_payload_bytes
        self.assertEqual(NativeEngine(self.lib,max_input_bytes=exact_bytes).dot_binary(x,y),18)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=exact_bytes-1).dot_binary(x,y)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).dot_binary(x,y)
        self.assertEqual(NativeEngine(self.lib,max_output_bytes=1).dot_binary(x,make((2,1))),0)
        for a,b,w in ((x,y,1),(x,make((2,)),3)):
            with self.assertRaises(ValueError):
                self.engine.dot_binary(a,b,max_multiplications=w)
        with self.assertRaises(TypeError):
            self.engine.dot_binary((1,-2),y)

    def test_forged_payload_raises_without_publishing(self):
        a = prepare_binary_dot_operand((1,2))
        b = prepare_binary_dot_operand((3,-4))
        out = C.create_string_buffer(b'\x11'*8,8)
        bad_payloads = (
            bytes([1,1,2,0,0]),  # magnitude greater than declared max at last item
            bytes([3,1,2,0,0]),  # maximum not actually present
            bytes([2,1,2,0,3]),  # invalid late sign
            bytes([2,0,2,1,0]),  # negative zero
        )
        fn = self.engine._dot_binary
        for bad in bad_payloads:
            n = C.c_size_t(999)
            self.assertEqual(fn(bad,len(bad),1,b._payload,b.packed_payload_bytes,b.width,
                                2,2,out,len(out),C.byref(n)),1)
            self.assertEqual(n.value,0)
            self.assertEqual(out.raw,b'\x11'*8)
        for malformed_len in (0,a.packed_payload_bytes-1,a.packed_payload_bytes+1):
            n = C.c_size_t(1)
            self.assertEqual(fn(a._payload,malformed_len,a.width,b._payload,b.packed_payload_bytes,b.width,
                                2,2,out,len(out),C.byref(n)),1)
            self.assertEqual(n.value,0)
        self.assertEqual(self.engine.dot_binary(a,b),-5)
