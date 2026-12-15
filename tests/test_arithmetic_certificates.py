"""Exact oracles and rejection tests for rational CRT dot products."""
from dataclasses import replace
from fractions import Fraction
from random import Random
import unittest

from axiom_gtc.arithmetic_certificates import (
    certify_rational_dot, verify_rational_dot,
)


class RationalDotCertificateTests(unittest.TestCase):
    def assert_exact(self, a, b):
        result = certify_rational_dot(a, b)
        self.assertEqual(result.value, sum(
            (Fraction(x) * Fraction(y) for x, y in zip(a, b, strict=True)), Fraction()))
        self.assertTrue(verify_rational_dot(a, b, result))
        return result

    def test_signed_and_denominators_noninvertible_in_modulus(self):
        a = (Fraction(2, 3), Fraction(-7, 5), Fraction(-1, 17), 3)
        b = (Fraction(5, 6), Fraction(2, 15), Fraction(4, 17), Fraction(-1, 2))
        self.assertLess(self.assert_exact(a, b).value, 0)
        self.assertEqual(self.assert_exact((-2,), (3,)).value, -6)

    def test_zero_and_cancellation(self):
        self.assertEqual(self.assert_exact([0, 0], [1, Fraction(2, 7)]).residues, ())
        result = self.assert_exact([Fraction(1, 3)] * 2, [1, -1])
        self.assertEqual(result.value, 0)
        self.assertTrue(result.residues)
        self.assertEqual(self.assert_exact([1, 1], [1, 0]).residues, (1,))

    def test_random_exact_oracle(self):
        rng = Random(13473)
        den = (1, 2, 3, 5, 17, 257, 65537)
        for size in (1, 2, 8, 41, 256):
            for _ in range(10):
                a, b = [tuple(Fraction(rng.randint(-10**18, 10**18), rng.choice(den))
                              for _ in range(size)) for _ in range(2)]
                self.assert_exact(a, b)

    def test_independent_verification_rejects_tampering(self):
        a, b = (Fraction(-5, 3), Fraction(3, 7)), (8, Fraction(1, 5))
        c = self.assert_exact(a, b)
        for false in (object(), replace(c, value=c.value + 1),
                      replace(c, value=Fraction(1, 11)),
                      replace(c, bound=c.bound + 1),
                      replace(c, scales=(True, c.scales[1])),
                      replace(c, residues=c.residues + (0,)),
                      replace(c, residues=(True,) + c.residues[1:]),
                      replace(c, residues=((-1,) + c.residues[1:]))):
            self.assertFalse(verify_rational_dot(a, b, false))

    def test_budgets_are_fail_closed(self):
        wide = [2**256 - 1] * 255 + [Fraction(1, 2**255)]
        for a, b, reason in (
                ([], [], 'length'),
                ([1], [1, 2], 'mismatched'),
                ([True], [1], 'expected'),
                ([1.5], [1], 'expected'),
                ([2**256], [1], 'coefficient'),
                ([Fraction(1, 2**255), Fraction(1, 3**160)], [1, 1], 'denominator'),
                ([1] * 257, [1] * 257, 'length'),
                (wide, wide, 'capacity')):
            with self.assertRaisesRegex(ValueError, reason):
                certify_rational_dot(a, b)
            with self.assertRaisesRegex(ValueError, reason):
                verify_rational_dot(a, b, object())


if __name__ == '__main__':
    unittest.main()
