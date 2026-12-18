import unittest
from fractions import Fraction as F
import numpy as np
from axiom_gtc.math_chain import compile_chain,reciprocal_series,apply_polynomial,recompress
from axiom_gtc.certified_precision import Variant,allocate_chain
from axiom_gtc.factored_activation import FactoredActivation
from axiom_gtc.factored_float import FloatFactors
class MathematicalChainTests(unittest.TestCase):
    def test_chain(self):
        a=np.ones((8,16),np.int8);b=np.eye(8,dtype=np.int8);p=compile_chain((a,b))
        x=np.ones((3,16),np.int16);self.assertEqual(p.eliminated,1);np.testing.assert_array_equal(p.apply(x),x.astype(np.int64)@a.astype(np.int64).T@b.astype(np.int64).T)
    def test_nonlinear(self):
        x=FactoredActivation(((1,),(2,)),((2,3),));y=apply_polynomial(x,(2,-1,3))
        self.assertEqual(y.materialize(),tuple(tuple(2-v+3*v*v for v in row) for row in x.materialize()))
        p=reciprocal_series(F(1,2),8);self.assertTrue(p.verify())
        for z in (F(-1,2),F(1,3),F(1,2)):
            self.assertLessEqual(abs(sum(c*z**i for i,c in enumerate(p.coefficients))-1/(1+z)),p.error)
    def test_recompression(self):
        rng=np.random.default_rng(42);x=FloatFactors(rng.normal(size=(64,8)),rng.normal(size=(8,64)));y,e=recompress(x,4)
        self.assertAlmostEqual(np.linalg.norm(x.dense()-y.dense()),e,places=9)
    def test_certified_allocation(self):
        w=((2,0),(0,2));a=((F(19,10),0),(0,F(19,10)))
        g=(Variant('exact',w,16),Variant('small',a,4))
        r=allocate_chain((w,w),(g,g),1,F(1,2));self.assertEqual(r['routes'],('small','small'))
        self.assertEqual(r['error'],F(39,100))
        self.assertEqual(allocate_chain((w,w),(g,g),1,0)['routes'],('exact','exact'))
