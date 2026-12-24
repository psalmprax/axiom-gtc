from importlib.util import find_spec
from unittest import TestCase, SkipTest, skipUnless
import numpy as np
from axiom_gtc.byte_decoder import initialize
from axiom_gtc.native_byte import NativeDecoder
from axiom_gtc.layout_prefill import LayoutPrefill, OPTIONS, extra_bytes, batch
from axiom_gtc.tile_prefill import runtime, Prefill


class LayoutTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.bits = sorted({256, runtime()[0].prefill_caps()})
        except (RuntimeError, FileNotFoundError) as e:
            raise SkipTest(str(e))

    def decoder(self):
        w = initialize(192, width=128, context=48, layers=2)
        w["head"][0] = 0.
        w["out1"][17] = 0.
        return NativeDecoder(w, packed=True, blocked=True, int8=True)

    def test_rounding_kv_and_continuation(self):
        d = self.decoder()
        x = bytes([0,255])+np.random.default_rng(814).bytes(46)
        expected = np.stack([d.step(y) for y in x])
        cached = d._kv.tobytes()
        for bits in self.bits:
            for option in OPTIONS:
                cap = extra_bytes(d, option[0])
                s = LayoutPrefill(d, option, budget=cap, bits=bits)
                actual = sum(a.nbytes for a in getattr(s, "_expanded", ())[2:])
                self.assertEqual(actual, cap)
                d.reset()
                d._kv.fill(0)
                output = np.vstack((d.step(x[0]), s(x[1:22], (1,2,3,4,5,6)),
                                    s(x[22:-1], (6,6,6,6,1)), d.step(x[-1])))
                self.assertEqual(output.tobytes(), expected.tobytes())
                self.assertEqual(d._kv.tobytes(), cached)

    def test_bounds(self):
        d = self.decoder()
        with self.assertRaises(MemoryError):
            LayoutPrefill(d, (2,1,1), budget=extra_bytes(d, 2)-1)
        for option in ((True,1,1), (2,2,1), (3,1,0), (1,0,1.)):
            with self.assertRaises(ValueError):
                LayoutPrefill(d, option)
        with self.assertRaises(ValueError):
            LayoutPrefill(d, (1,1,1))(b"abcdeff", (7,))
        self.assertEqual(d._pos, 0)

    @skipUnless(find_spec("scientia_x"), "SCIENTIA-X checkout required")
    def test_batch_empty_state_order_and_no_alias(self):
        s = Prefill(self.decoder(), maximum=6)
        prompts = [b"carbon", b"ca", b"cab", b"ca", b"cart", b"c", b"\x00"]
        expected, original = batch(s, prompts, share=False)
        for mode in (True, "auto"):
            out, count = batch(s, prompts, share=mode)
            self.assertLess(count, original)
            for x,y in zip(expected,out):
                self.assertEqual(x.tobytes(), y.tobytes())
            self.assertFalse(np.shares_memory(out[1],out[3]))
            self.assertEqual(s.decoder._pos, 0)
            self.assertFalse(s.decoder._kv.any())
        for n in (15, 16):
            p = [b"x"*n+bytes([v])*(48-n) for v in range(4)]
            self.assertEqual(batch(s,p,share="auto")[1], 192 if n < 16 else 144)
        s.decoder.step(1)
        with self.assertRaises(ValueError):
            batch(s,prompts)
        self.assertEqual(s.decoder._pos, 1)
