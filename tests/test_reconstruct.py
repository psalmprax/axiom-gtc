import os
import unittest
from fractions import Fraction
from math import gcd
from axiom_gtc import rational_reconstruct, NativeEngine, IsolatedNativeEngine, crt


def cases():
    # Independent exhaustive enumeration, including composite moduli, zero,
    # negative numerators, nonunits and empty reconstruction sets.
    for m in range(2,31):
        for A in range(0,5):
            for B in range(1,min(6,m)):
                if 2*A*B>=m:
                    continue
                solutions={}
                for a in range(-A,A+1):
                    for b in range(1,B+1):
                        if gcd(a,b)==gcd(b,m)==1:
                            x=a*pow(b,-1,m)%m
                            assert x not in solutions
                            solutions[x]=Fraction(a,b)
                for x in range(m):
                    yield (x,m,A,B),solutions.get(x)


class RationalReconstructionTests(unittest.TestCase):
    def test_exhaustive_reference(self):
        for args,expected in cases():
            if expected is None:
                with self.assertRaises(ValueError): rational_reconstruct(*args)
            else:
                self.assertEqual(rational_reconstruct(*args),expected)

    def test_bounds_and_large_exact(self):
        x,m=crt([3*pow(5,-1,p)%p for p in (101,103)],[101,103])
        self.assertEqual(rational_reconstruct(x,m,3,5),Fraction(3,5))
        self.assertEqual(rational_reconstruct(-60,101,5,10),Fraction(3,5))
        self.assertEqual(rational_reconstruct(0,2,0,1),0)
        for args in [(1,100,5,10),(1,1,1,1),(1,9,-1,2),(1,9,0,9),(1,9,1,0),(True,9,1,2)]:
            with self.assertRaises((ValueError,TypeError)): rational_reconstruct(*args)
        m=2**4095-1; a=-(2**1000+1); b=2**1000
        x=a*pow(b,-1,m)%m
        self.assertEqual(rational_reconstruct(x,m,abs(a),b),Fraction(a,b))


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class NativeRationalReconstructionTests(unittest.TestCase):
    def test_exhaustive_native(self):
        engine=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        for args,expected in cases():
            if expected is None:
                with self.assertRaises(ValueError): engine.rational_reconstruct(*args)
            else:
                self.assertEqual(engine.rational_reconstruct(*args),expected)

    def test_native_large_and_worker(self):
        lib=os.environ['GTC_NATIVE_LIBRARY']
        engine=NativeEngine(lib); isolated=IsolatedNativeEngine(lib)
        m=2**4095-1; a=-(2**1000+1); b=2**1000
        x=a*pow(b,-1,m)%m
        self.assertEqual(engine.rational_reconstruct(x,m,abs(a),b),Fraction(a,b))
        self.assertEqual(isolated.rational_reconstruct(41,101,5,10),Fraction(3,5))
        with self.assertRaises(ValueError): isolated.rational_reconstruct(1,100,5,10)
