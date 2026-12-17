import unittest
from dataclasses import replace
import numpy as np
from axiom_gtc.polynomial_circuit import synthesize_polynomials
from axiom_gtc.factored_activation import FactoredActivation

class PolynomialTests(unittest.TestCase):
    def test_exact_nonlinear(self):
        p=((((2,1),2),((1,1),3),((0,0),-1)),(((2,1),4),((1,1),6),((0,0),7)))
        c=synthesize_polynomials(2,p);self.assertTrue(c.verify(p))
        for x in range(-3,4):
            for y in range(-3,4):self.assertEqual(c.apply([x,y]),(2*x*x*y+3*x*y-1,4*x*x*y+6*x*y+7))
        self.assertFalse(replace(c,outputs=(0,c.outputs[1])).verify(p))
    def test_hadamard(self):
        a=FactoredActivation(((1,2),(3,4)),((2,0,1),(1,3,2)))
        b=FactoredActivation(((2,),(4,)),((1,-1,2),))
        np.testing.assert_array_equal(a.hadamard(b).materialize(),np.array(a.materialize())*np.array(b.materialize()))
