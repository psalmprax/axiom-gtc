import unittest
from itertools import product
from frontier import *

def compositions(n,m):
    if m==1:yield (n,);return
    for i in range(n+1):
        for x in compositions(n-i,m-1):yield (i,)+x
class TestFrontier(unittest.TestCase):
    def exhaustive(self,net):
        ref,_=net.propagate()
        mass=Fraction(0)
        for q in compositions(sum(net.inputs),net.m):
            c,_=net.query(q)
            self.assertEqual(as_gi(c),as_gi(ref.get(q,0)))
            mass+=Fraction(norm2(c)*fprod(q),net.denominator)
        self.assertEqual(mass,1)
    def test_depths_complex(self):
        for d in (1,2,3,4,5):self.exhaustive(Network(ring_layers(4,d,True),(1,1,1,0)))
    def test_depths_real(self):
        self.exhaustive(Network(ring_layers(6,4),(1,0)*3))
    def test_crossed_layout(self):
        layers=( ((0,1,H),(2,3,H),(4,5,H)),((0,3,C),(1,4,C),(2,5,C)),((0,5,H),(1,2,H),(3,4,H)) )
        self.exhaustive(Network(layers,(1,0,1,0,1,0)))
    def test_large_gaussian(self):
        a=GI(10**30,10**40);self.assertEqual(a*a.conj(),GI(10**60+10**80));self.assertEqual(a**0,GI(1))
    def test_nonunitary(self):
        with self.assertRaises(ValueError):Network((((0,1,((1,1),(0,1))),),),(1,1))
    def test_cap(self):
        n=Network(ring_layers(6,4,True),(1,0)*3)
        with self.assertRaises(CapExceeded):n.query((1,0)*3,cap=1)
    def test_vacuum_and_number(self):
        n=Network(ring_layers(6,4,True),(0,)*6)
        self.assertEqual(n.probability((0,)*6),1);self.assertEqual(n.probability((1,0)*3),0)
if __name__=="__main__":unittest.main()
