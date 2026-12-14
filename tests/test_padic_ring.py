import os
import unittest
from fractions import Fraction
from axiom_gtc import NativeEngine, IsolatedNativeEngine, padic_ring


def check_small(test,fn):
    # Independent exhaustive enumeration using integer ring laws and searching
    # inverses, not the implementation's modular inverse routine.
    for p,n in [(2,1),(2,2),(2,3),(2,4),(3,1),(3,2),(3,3),(5,1),(5,2)]:
        m=p**n
        for x in range(m):
            test.assertEqual(fn(x-m,p,n),x)
            inv=next((i for i in range(m) if x*i%m==1),None)
            if inv is None:
                with test.assertRaises(ValueError): fn(x,p,n,operation='inv')
            else: test.assertEqual(fn(x,p,n,operation='inv'),inv)
            for y in range(m):
                for op,want in [('add',(x+y)%m),('sub',(x-y)%m),('mul',x*y%m)]:
                    test.assertEqual(fn(x,p,n,operation=op,b=y),want)
                if inv is not None:
                    test.assertEqual(fn(y,p,n,operation='div',b=x),y*inv%m)
                else:
                    with test.assertRaises(ValueError): fn(y,p,n,operation='div',b=x)


def check_boundary(test,fn):
    test.assertEqual(fn(Fraction(1,3),2,4),11)
    test.assertEqual(fn(Fraction(-5,7),3,5),next(i for i in range(243) if (7*i+5)%243==0))
    test.assertEqual(fn(Fraction(7,3),2,4,operation='mul',b=Fraction(3,5)),11)
    test.assertEqual(fn(-1,2,4095),2**4095-1)
    test.assertEqual(fn(-1,2,4095,operation='mul',b=-1),1)
    for p,n,a,kw in [(4,2,1,{}),(2,0,1,{}),(2,4096,1,{}),(3,4095,1,{}),(2,3,Fraction(1,2),{}),
                      (2,3,1,{'operation':'mul'}),(2,3,1,{'operation':'inv','b':1}),
                      (2,3,True,{}),(True,3,1,{}),(2,True,1,{}),(2,3,1,{'operation':'bad'}),
                      (2,3,1,{'operation':'div','b':2})]:
        with test.assertRaises((ValueError,TypeError)): fn(a,p,n,**kw)
    # Precision reduction must commute with ring operations for integral data.
    for p in (2,3,5,7):
        for n in range(1,5):
            for x,y in [(-15,22),(19,-47),(0,0)]:
                for op in ('add','sub','mul'):
                    test.assertEqual(fn(x,p,n+1,operation=op,b=y)%p**n,fn(x,p,n,operation=op,b=y))


class PadicReferenceTests(unittest.TestCase):
    def test_exhaustive(self): check_small(self,padic_ring)
    def test_boundary(self): check_boundary(self,padic_ring)


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class PadicNativeTests(unittest.TestCase):
    def setUp(self): self.engine=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
    def test_exhaustive(self): check_small(self,self.engine.padic_ring)
    def test_boundary(self): check_boundary(self,self.engine.padic_ring)
    def test_worker(self):
        engine=IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        self.assertEqual(engine.padic_ring(Fraction(7,3),2,4,operation='mul',b=Fraction(3,5)),11)
        with self.assertRaises(ValueError): engine.padic_ring(2,2,4,operation='inv')
