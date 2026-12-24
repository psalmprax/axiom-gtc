import ctypes as c
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from axiom_gtc.byte_decoder import initialize
from axiom_gtc.native_byte import NativeDecoder
from axiom_gtc.tile_prefill import Prefill, projection, runtime
from axiom_gtc import tile_cuda


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.bits = sorted({256, runtime()[0].prefill_caps()})
        except (RuntimeError, FileNotFoundError) as exc:
            raise unittest.SkipTest(str(exc))

    def test_all_tiles_partial_and_resume(self):
        for width in (64, 128, 256):
            w = initialize(184, width=width, context=39, layers=2)
            w["down0"][1] = 0.
            d = NativeDecoder(w, packed=True, blocked=True, int8=True)
            data = np.random.default_rng(width).bytes(39)
            expected = np.stack([d.step(x) for x in data])
            kv = d._kv.copy()
            for bits in self.bits:
                call = Prefill(d, bits=bits)
                for tile in range(1, 13):
                    d.reset()
                    d._kv.fill(0)
                    prefix = d.step(data[0])
                    group = (tile, 1, tile)
                    end = 1+sum(group)
                    a = call(data[1:end], group)
                    b = call(data[end:-1], (1,)*(38-end))
                    suffix = d.step(data[-1])
                    out = np.vstack([prefix, a, b, suffix])
                    self.assertEqual(out.tobytes(), expected.tobytes())
                    self.assertEqual(kv.tobytes(), d._kv.tobytes())

    def test_inputs_before_state_changes(self):
        d = NativeDecoder(initialize(70), packed=True, blocked=True, int8=True)
        s = Prefill(d, maximum=6)
        d.step(1)
        old = d._kv.tobytes()
        for x, p in [(b"", ()), (b"xx", (True, 1)), (b"x", (0, 1)), (b"x", (2,)),
                     (b"x"*7, (7,)), (b"x"*48, (6,)*8), ([7], (1,)), (b"x", (1.0,))]:
            with self.assertRaises(ValueError):
                s(x, p)
            self.assertEqual(d._pos, 1)
            self.assertEqual(old, d._kv.tobytes())
        with self.assertRaises(ValueError):
            projection(512, "2")
        with self.assertRaises(ValueError):
            Prefill(NativeDecoder(initialize(1), packed=True))


class ProjectionTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "C++ compiler missing")
    def test_cuda_body_on_host(self):
        for tile in (1, 2, 4, 6, 8):
            with TemporaryDirectory() as td:
                src = Path(td)/"test.cpp"
                src.write_text(tile_cuda.projection(tile, host=True))
                lib = src.with_suffix(".so")
                subprocess.run(["g++", "-shared", "-O2", "-fPIC", str(src), "-o", str(lib)],
                               check=True)
                fn = c.CDLL(str(lib)).apply
                fn.argtypes = [np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in
                               (np.int8, np.float32, np.float32, np.float32)]+[c.c_int]*3
                fn.restype = None
                for rows, n, cols in [(1, 1, 1), (17, 63, 135), (47, 256, 768)]:
                    w, s, x, expected = tile_cuda.fixture(317, rows, n, cols)
                    out = np.full_like(expected, np.nan)
                    fn(w, s, x, out, rows, n, cols)
                    np.testing.assert_array_equal(out, expected)
