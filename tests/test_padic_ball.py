import os
import random
import unittest
from fractions import Fraction
from axiom_gtc import NativeEngine, IsolatedNativeEngine, padic_ball, padic_ball_op


def power(p,n):
    return Fraction(p)**n


def center(a):
    p,v,n,u=a
    return power(p,v)*u


def integral(x,p):
    return Fraction(x).denominator%p!=0


def in_ball(x,a):
    p,v,n,u=a
    return integral((x-center(a))/power(p,n),p)


def image_check(test,fn,a,op,b=None):
    p,v,n,u=a
    # Each input ball has p representatives modulo its next absolute digit.
    # Check containment and sharpness: all p next-digit output cosets occur.
    if (op=='inv' and not u) or (op=='div' and not b[3]):
        with test.assertRaises(ValueError): fn(a,op,b)
        return
    result=fn(a,op,b)
    test.assertEqual(result[0],p)
    _,V,N,U=result
    test.assertLessEqual(V,N)
    if V==N: test.assertEqual(U,0)
    else:
        test.assertTrue(0<U<p**(N-V))
        test.assertNotEqual(U%p,0)
    cosets=set()
    for i in range(p):
        x=center(a)+i*power(p,n)
        ys=[None] if b is None else [center(b)+j*power(p,b[2]) for j in range(p)]
        for y in ys:
            if op=='add': z=x+y
            elif op=='sub': z=x-y
            elif op=='mul': z=x*y
            elif op=='inv': z=1/x
            else: z=x/y
            test.assertTrue(in_ball(z,result),(a,op,b,result,z))
            d=(z-center(result))/power(p,N)
            cosets.add(d.numerator*pow(d.denominator,-1,p)%p)
    test.assertEqual(cosets,set(range(p)),(a,op,b,result))


def check_images(test,create,operate):
    for p in (2,3,5):
        rng=random.Random(310+p)
        for _ in range(120):
            a=Fraction(rng.randrange(-40,41),rng.randrange(1,30)); b=Fraction(rng.randrange(-40,41),rng.randrange(1,30))
            A=create(a,p,rng.randrange(-3,6)); B=create(b,p,rng.randrange(-3,6))
            test.assertTrue(in_ball(a,A)); test.assertTrue(in_ball(b,B))
            for op in ('add','sub','mul','div'): image_check(test,operate,A,op,B)
            image_check(test,operate,A,'inv')


def boundaries(test,create,operate):
    a=create(Fraction(1,2),2,3)
    test.assertEqual(a,(2,-1,3,1))
    test.assertEqual(operate(a,'inv'),(2,1,5,1))
    test.assertEqual(operate(a,'sub',a),(2,3,3,0))  # independent uncertainty
    test.assertEqual(operate(a,'mul',a),(2,-2,2,1))
    test.assertEqual(operate(a,'div',a),(2,0,4,1))
    zero=create(0,2,-3)
    test.assertEqual(zero,(2,-3,-3,0))
    test.assertEqual(operate(zero,'mul',a),(2,-4,-4,0))
    test.assertEqual(operate(zero,'div',a),(2,-2,-2,0))
    test.assertEqual(operate(zero,'add',a),zero)
    test.assertEqual(operate(a,'add',create(Fraction(-1,2),2,5)),(2,3,3,0))
    test.assertEqual(create(-1,2,4095),(2,0,4095,2**4095-1))
    test.assertEqual(create(Fraction(1,2**4095),2,-4094),(2,-4095,-4094,1))
    for x,p,n in [(1,4,2),(1,True,2),(1,2,True),(1,2,4096),(1,3,4095),(Fraction(1,2**4095),2,1)]:
        with test.assertRaises((ValueError,TypeError)): create(x,p,n)
    for bad in [(2,0,2,2),(2,2,2,1),(2,3,2,1),(2,0,2,4),(2,0,2,-1),(2,True,2,1),(4,0,2,1),(2,-4096,2,1)]:
        with test.assertRaises((ValueError,TypeError)): operate(bad,'inv')
    with test.assertRaises(ValueError): operate(a,'add',create(1,3,2))
    with test.assertRaises(ValueError): operate(a,'div',zero)
    with test.assertRaises(ValueError): operate(zero,'inv')
    with test.assertRaises(ValueError): operate(a,'inv',a)
    with test.assertRaises(ValueError): operate(a,'add')
    with test.assertRaises(ValueError): operate(a,'bad',a)
    with test.assertRaises(ValueError): operate(create(2**3000,2,3001),'mul',create(2**3000,2,3001))


class PadicBallReference(unittest.TestCase):
    def test_images(self): check_images(self,padic_ball,padic_ball_op)
    def test_boundaries(self): boundaries(self,padic_ball,padic_ball_op)


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class PadicBallNative(unittest.TestCase):
    def setUp(self): self.engine=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
    def test_images(self): check_images(self,self.engine.padic_ball,self.engine.padic_ball_op)
    def test_boundaries(self): boundaries(self,self.engine.padic_ball,self.engine.padic_ball_op)
    def test_differential(self):
        rng=random.Random(742)
        for _ in range(500):
            p=rng.choice([2,3,5,7,101]); n=rng.randrange(-10,30); m=rng.randrange(-10,30)
            a=Fraction(rng.randrange(-1000,1001),rng.randrange(1,1001)); b=Fraction(rng.randrange(-1000,1001),rng.randrange(1,1001))
            A=padic_ball(a,p,n); B=padic_ball(b,p,m)
            self.assertEqual(self.engine.padic_ball(a,p,n),A); self.assertEqual(self.engine.padic_ball(b,p,m),B)
            for op in ('add','sub','mul','inv','div'):
                rhs=None if op=='inv' else B
                try: expected=padic_ball_op(A,op,rhs)
                except ValueError:
                    with self.assertRaises(ValueError): self.engine.padic_ball_op(A,op,rhs)
                else: self.assertEqual(self.engine.padic_ball_op(A,op,rhs),expected)
    def test_worker(self):
        engine=IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        A=engine.padic_ball(Fraction(1,2),2,3)
        self.assertEqual(A,(2,-1,3,1))
        self.assertEqual(engine.padic_ball_op(A,'inv'),(2,1,5,1))
        self.assertEqual(engine.padic_ball_op(A,'sub',A),(2,3,3,0))
        with self.assertRaises(ValueError): engine.padic_ball_op(A,'div',(2,1,1,0))
