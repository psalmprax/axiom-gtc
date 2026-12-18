"""Bit-identity of the NeoX projection kernels across instruction sets.

The engine picks AVX2+FMA dot kernels when the CPU has them and scalar ones
otherwise (and on non-x86 builds). Each scalar kernel mirrors its AVX2
counterpart's accumulator layout, fused multiply-adds and reduction order, so
both must return exactly the same binary32 value; otherwise logits, top-1
agreement and NLL gates would depend on the host. The register-tile kernels
used for batched rows must equal the per-row dot for any row count, which
also exercises splitting requests larger than one four-row tile.

Comparisons are on raw bit patterns, never with a tolerance. High-dynamic-range
inputs are included because they make summation order visible in the result.
"""
import ctypes as C
import os
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - CI installs NumPy
    np = None

LENGTHS = tuple(range(1, 41)) + (47, 48, 49, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1000, 4095, 4096, 16384)


def bits(value):
    return int(np.float32(value).view(np.uint32))


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY') and np is not None, 'native library and NumPy required')
class NeoXKernelPortabilityTests(unittest.TestCase):
    def setUp(self):
        lib = C.CDLL(os.environ['GTC_NATIVE_LIBRARY'])
        self.float_dot = lib.gtc_neox_test_float_dot
        self.float_dot.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_int]
        self.float_dot.restype = C.c_int
        self.quant_dot = lib.gtc_neox_test_quant_dot
        self.quant_dot.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_size_t, C.c_void_p, C.c_int]
        self.quant_dot.restype = C.c_int
        self.tile = lib.gtc_neox_test_tile
        self.tile.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_size_t, C.c_size_t, C.c_void_p]
        self.tile.restype = C.c_int

    @staticmethod
    def activations(rng, n, wide):
        x = rng.normal(size=n).astype(np.float32)
        if wide:
            x *= rng.choice(np.array([1e-4, 1.0, 1e4], dtype=np.float32), size=n)
        return x

    @staticmethod
    def weights(rng, bits_, n):
        if bits_ == 32:
            return rng.normal(size=n).astype(np.float32)
        if bits_ == 16:
            return rng.integers(-32768, 32768, size=n, dtype=np.int16)
        if bits_ == 8:
            return rng.integers(-128, 128, size=n, dtype=np.int8)
        return rng.integers(0, 256, size=(n + 1)//2, dtype=np.uint8)   # packed nibbles

    def dot(self, bits_, w, x, isa):
        out = np.empty(1, np.float32)
        if bits_ == 32:
            status = self.float_dot(x.ctypes.data, w.ctypes.data, len(x), out.ctypes.data, isa)
        else:
            status = self.quant_dot(w.ctypes.data, bits_, x.ctypes.data, len(x), out.ctypes.data, isa)
        return status, out[0]

    def test_scalar_and_avx2_dot_kernels_are_bit_identical(self):
        rng = np.random.default_rng(20261218)
        compared = 0
        for bits_ in (32, 16, 8, 4):
            for n in LENGTHS:
                for wide in (False, True):
                    w, x = self.weights(rng, bits_, n), self.activations(rng, n, wide)
                    scalar_status, scalar = self.dot(bits_, w, x, 0)
                    self.assertEqual(scalar_status, 0, (bits_, n))
                    avx_status, avx = self.dot(bits_, w, x, 1)
                    if avx_status == 3:
                        continue   # no AVX2+FMA: the scalar kernel is the only path
                    self.assertEqual(avx_status, 0, (bits_, n))
                    with self.subTest(bits=bits_, n=n, wide=wide):
                        self.assertEqual(bits(scalar), bits(avx), (float(scalar), float(avx)))
                    compared += 1
        if not compared:
            self.skipTest('host lacks AVX2+FMA; scalar kernels ran but nothing to compare')

    def test_tiles_equal_per_row_dot_for_any_row_count(self):
        rng = np.random.default_rng(902114)
        for bits_ in (32, 16, 8, 4):
            for n in (1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 512, 1000):
                w = self.weights(rng, bits_, n)
                for rows in (1, 2, 3, 4, 5, 7, 8, 9, 16, 17):
                    x = np.stack([self.activations(rng, n, r % 2 == 1) for r in range(rows)])
                    out = np.full(rows, np.nan, np.float32)
                    status = self.tile(w.ctypes.data, bits_, x.ctypes.data, n, rows, out.ctypes.data)
                    if status == 3:
                        self.skipTest('register tiles exist only on the AVX2+FMA path')
                    self.assertEqual(status, 0, (bits_, n, rows))
                    for r in range(rows):
                        _, expected = self.dot(bits_, w, np.ascontiguousarray(x[r]), 0)
                        with self.subTest(bits=bits_, n=n, rows=rows, row=r):
                            self.assertEqual(bits(out[r]), bits(expected))

    def test_hooks_reject_invalid_requests(self):
        w = np.zeros(8, np.int8); x = np.zeros(8, np.float32); out = np.zeros(1, np.float32)
        self.assertEqual(self.quant_dot(w.ctypes.data, 3, x.ctypes.data, 8, out.ctypes.data, 0), 1)
        self.assertEqual(self.quant_dot(w.ctypes.data, 8, x.ctypes.data, 0, out.ctypes.data, 0), 1)
        self.assertEqual(self.quant_dot(w.ctypes.data, 8, x.ctypes.data, 8, out.ctypes.data, 2), 1)
        self.assertEqual(self.tile(w.ctypes.data, 8, x.ctypes.data, 8, 0, out.ctypes.data), 1)
        self.assertEqual(self.tile(w.ctypes.data, 8, x.ctypes.data, 8, 65, out.ctypes.data), 1)
        x[3] = np.inf
        self.assertEqual(self.quant_dot(w.ctypes.data, 8, x.ctypes.data, 8, out.ctypes.data, 0), 1)


if __name__ == '__main__':
    unittest.main()
