"""Capacity replay and actual native-recovery controls beyond 128/24."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from axiom_gtc.css_code_sector import rank, parity
from axiom_gtc.direct_sum_css import DirectSumCSSCode, DirectSumCSSSector
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_parity_ml import NativeParityMLDecoder
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.parity_twelve_css64 import TWELVE_TARGET_MASK, parity_twelve_css64

ROOT = Path(__file__).resolve().parents[1]
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
CNOT = np.eye(4)
CNOT[:, [1, 3]] = CNOT[:, [3, 1]]


class ScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = parity_twelve_css64()
        cls.r = json.loads((ROOT / "benchmarks/direct-sum-css-scaling-receipt.json").read_text())

    def test_receipt_source_and_exact_independent_failure_composition(self):
        for name, digest in self.r["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
        cert = ROOT / "benchmarks/data/qec64-parity-next1112.json"
        self.assertEqual(hashlib.sha256(cert.read_bytes()).hexdigest(), self.r["source_certificate_sha256"])
        prior = json.loads((ROOT / "benchmarks/direct-sum-css-receipt.json").read_text())
        self.assertEqual(self.r["rows"][1]["exact_any_block_failure"], prior["noise_bounds"]["two_blocks_any_failure"])
        source = json.loads(cert.read_text())["selected"]
        low, high = Fraction(source["exact_lower"]), Fraction(source["exact_upper"])
        for n, row in enumerate(self.r["rows"], 1):
            bound = row["exact_any_block_failure"]
            for val, side in ((low, "lower"), (high, "upper")):
                # Independent binomial sum, not 1-(1-p)^n.
                expected = sum(math.comb(n, k) * val ** k * (1 - val) ** (n - k) for k in range(1, n + 1))
                self.assertEqual(Fraction(bound["exact_" + side]), expected)

    def test_exact_global_masks_and_active_payloads(self):
        for n, row in enumerate(self.r["rows"], 1):
            d = DirectSumCSSCode((self.c,) * n)
            self.assertEqual((d.n, d.k), (64 * n, 12 * n))
            self.assertEqual((rank(d.sx), rank(d.sz)), (19 * n, 33 * n))
            self.assertTrue(all(not parity(x, z) for x in d.sx for z in d.sz))
            self.assertTrue(all(parity(x, z) == (i == j)
                                for i, x in enumerate(d.lx) for j, z in enumerate(d.lz)))
            for key, values in row["geometry"]["exact_masks"].items():
                self.assertEqual(tuple(map(int, values)), getattr(d, key))
            words = (0,) * (n - 1) + (1 << 63,)
            self.assertEqual(d.split(d.join(words)), words)
            self.assertEqual(d.join(words), 1 << (64 * n - 1))
            self.assertEqual(row["product"]["logical_coefficient_bytes"], 32 * d.k)
            self.assertEqual(row["full_12_factors"]["logical_coefficient_bytes"], n * 65536)
            self.assertLess(row["full_12_factors"]["max_logical_amplitude_error"], 1e-14)
            if n > 1:
                e = row["entangled_16"]
                self.assertEqual(e["logical_coefficient_bytes"], 1048576)
                self.assertTrue(all(v > 1e-8 for v in e["second_schmidt_coefficient_each_module_cut"]))
                self.assertAlmostEqual(e["decoded_fidelity"], 1.0, places=12)
                self.assertLess(e["undetected_logical_fidelity"], .999)
                self.assertTrue(all(row["full_12_factors"]["budget_refusal_controls"].values()))
        self.assertTrue(self.r["five_block_budget_refused"])
        with self.assertRaises(ValueError):
            DirectSumCSSCode((self.c,) * 5)

    def test_actual_native_high_coordinates_and_cross_module_recovery(self):
        with NativeFusedPhysicalX7(self.c, TWELVE_TARGET_MASK) as nx, NativePackedZML(self.c) as nz:
            decoder = NativeParityMLDecoder(nx, nz)
            rng = np.random.default_rng(42)
            for n in (3, 4):
                d = DirectSumCSSCode((self.c,) * n)
                active = tuple(12 * i for i in range(n))
                s = DirectSumCSSSector(d, tuple((q,) for q in active))
                s.logical(H, (active[0],))
                for q in active[1:]:
                    s.logical(CNOT, (active[0], q))
                before = np.abs(s.factors[0][1].copy())
                for _ in range(8):
                    xs = [sum(1 << int(q) for q in rng.choice(64, 3, replace=False)) for _ in range(n)]
                    zs = [sum(1 << int(q) for q in rng.choice(64, 3, replace=False)) for _ in range(n)]
                    s.pauli(d.join(xs), d.join(zs))
                    self.assertIsNotNone(s.correct((decoder,) * n))
                np.testing.assert_allclose(np.abs(s.factors[0][1]), before, atol=1e-14)
                # A late-module abstention must not clear earlier modules.
                class Bad:
                    code = self.c
                    def representative(self, syndrome):
                        return None
                s.pauli((1 << 2) | (1 << (64 * n - 1)), 0)
                syn, x, z = s.syndrome(), s.x, s.z
                self.assertIsNone(s.correct((decoder,) * (n - 1) + (Bad(),)))
                self.assertEqual((s.syndrome(), s.x, s.z), (syn, x, z))
                self.assertIsNotNone(s.correct((decoder,) * n))

    def test_expansion_refusal_atomic_high_capacity(self):
        for n in (3, 4):
            d = DirectSumCSSCode((self.c,) * n)
            groups = tuple(tuple(range(12 * i, 12 * (i + 1))) for i in range(n))
            q = DirectSumCSSSector(d, groups)
            before = [(s, v.copy()) for s, v in q.factors]
            with self.assertRaises(ValueError):
                q.logical(CNOT, (0, 12))
            for a, b in zip(before, q.factors, strict=True):
                self.assertEqual(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])
            with self.assertRaises(ValueError):
                q.logical_state()


if __name__ == "__main__":
    unittest.main()
