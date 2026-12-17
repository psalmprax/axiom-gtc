import unittest
from dataclasses import replace
from fractions import Fraction
from axiom_gtc.polynomial import SparsePolynomial
from axiom_gtc.rational_rewrite import simplify_rational,equal_on_common_domain
def p(*terms):return SparsePolynomial(1,tuple(terms))
class RationalTests(unittest.TestCase):
    def test_domain_and_gcd(self):
        # (x^2-1)/(x^2-2x+1)=(x+1)/(x-1), x!=1.
        a=p(((0,),-1),((2,),1));b=p(((0,),1),((1,),-2),((2,),1))
        c=simplify_rational(a,b);self.assertTrue(c.verify(a,b))
        self.assertEqual(c.numerator,p(((0,),1),((1,),1)));self.assertEqual(c.denominator,p(((0,),-1),((1,),1)))
        self.assertEqual(c.evaluate([3]),Fraction(2))
        with self.assertRaises(ZeroDivisionError):c.evaluate([1])
        self.assertFalse(replace(c,guard=p(((0,),1))).verify(a,b))
        self.assertTrue(equal_on_common_domain(a,b,c.numerator,c.denominator))
    def test_removable_pole(self):
        a=p(((0,),-1),((2,),1));b=p(((0,),-1),((1,),1))
        c=simplify_rational(a,b);self.assertEqual(c.denominator,p(((0,),1)))
        with self.assertRaises(ZeroDivisionError):c.evaluate([1])
        self.assertEqual(c.evaluate([2]),3)
    def test_multivariate_monomial(self):
        a=SparsePolynomial(2,(((1,1),2),((2,1),4)))
        b=SparsePolynomial(2,(((1,1),6),))
        c=simplify_rational(a,b);self.assertTrue(c.verify(a,b));self.assertEqual(c.evaluate([2,3]),Fraction(5,3))
        with self.assertRaises(ZeroDivisionError):c.evaluate([2,0])
