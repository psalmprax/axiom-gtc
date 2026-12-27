import unittest,random
from symmetry import *
from fractions import Fraction
def compositions(n,m):
    if m==1:yield (n,);return
    for i in range(n+1):
        for t in compositions(n-i,m-1):yield (i,)+t

class Tests(unittest.TestCase):
    def exhaustive(self,net):
        a,ss,info=discover(net)
        mass=Fraction(0)
        for q in compositions(sum(net.inputs),net.m):
            c=permanent_reference(a,net.inputs,q)
            self.assertEqual(c,permanent_dp(a,net.inputs,q))
            self.assertEqual(c,as_gi(net.query(q)[0]))
            if suppressor(ss,q):self.assertFalse(c)
            for s in ss:self.assertEqual(permanent_reference(a,net.inputs,s.transform(q)),ROOTS[s.character(q)]*c)
            mass+=Fraction(norm2(c)*fprod(q),net.denominator)
        self.assertEqual(mass,1)
        return a,ss,info
    def test_complex_deep(self):
        n=Network(cube_layers(2,extra=(0,)),(1,1,1,1))
        a,s,info=self.exhaustive(n)
        self.assertEqual(info['transfer_components'],1);self.assertGreater(len(s),0)
        self.assertTrue(any(x.output_perm!=tuple(range(4)) for x in s))
    def test_shuffled_labels(self):
        labels=(2,0,3,1)
        n=Network(cube_layers(2,extra=(0,),shuffle=labels),(1,1,1,1))
        _,ss,info=self.exhaustive(n);self.assertGreater(len(ss),0)
    def test_twist(self):
        n=Network(phase_twist(cube_layers(2,extra=(0,))),(1,1,1,1))
        self.exhaustive(n)
    def test_no_invariant(self):
        n=Network(cube_layers(3,extra=(0,)),(1,1,1,0,0,0,0,0))
        _,ss,info=discover(n);self.assertEqual(len(ss),0)
    def test_group_cap(self):
        n=Network(cube_layers(3,extra=(0,)),(1,)*8)
        _,ss,info=discover(n,cap=2);self.assertTrue(info['truncated'])
if __name__=="__main__":unittest.main()
