"""Exact rational proof and negative controls for retained polynomial."""
import unittest
from fractions import Fraction
from axiom_gtc.r36_qsvt import ridge_coefficients
from axiom_gtc.r36_qsvt_rational import sqrt_bounds,prove_ridge_uniform
class R36RationalTests(unittest.TestCase):
    def test_strict_root_brackets(self):
        for n,d in ((1,10),(11,10)):
            a,b=sqrt_bounds(n,d)
            self.assertLessEqual(a*a,Fraction(n,d))
            self.assertLess(Fraction(n,d),b*b)
    def test_complete_integer_grid_and_tail(self):
        c=ridge_coefficients(19)
        proof=prove_ridge_uniform(c)
        self.assertTrue(proof['proved'])
        self.assertEqual(proof['positive_dyadic_grid_points'],32769)
        self.assertLess(Fraction(proof['maximum_uniform_error_upper']),Fraction(3,1000))
    def test_negative_controls(self):
        c=ridge_coefficients(19)
        bad=c.copy();bad[1]+=.01
        for v in (bad,c[:-1],c+.01):
            with self.assertRaises(ValueError):prove_ridge_uniform(v)
if __name__=='__main__':unittest.main()
