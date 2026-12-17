import unittest
from fractions import Fraction as F
import numpy as np
from axiom_gtc.roundoff import dot_envelope,MAX
class RoundoffTests(unittest.TestCase):
    def test_sequential(self):
        rng=np.random.default_rng(42)
        for _ in range(30):
            a=rng.uniform(-1,1,16).astype(np.float32);b=rng.uniform(-1,1,16).astype(np.float32)
            x=tuple(F(float(z)) for z in a);w=tuple(F(float(z)) for z in b)
            exact=sum(i*j for i,j in zip(x,w));z=np.float32(0)
            for i,j in zip(a,b):z=np.float32(z+np.float32(i*j))
            c=dot_envelope(tuple(map(abs,x)),tuple(map(abs,w)))
            self.assertLessEqual(abs(F(float(z))-exact),c.rounding_error)
            self.assertLessEqual(dot_envelope(tuple(map(abs,x)),tuple(map(abs,w)),fma=True).rounding_error,c.rounding_error)
        with self.assertRaises(OverflowError):dot_envelope((MAX,),(MAX,))
