import unittest
from constants import *
class Tests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(root(20),ONE);self.assertEqual(root(10),integer(-1));self.assertEqual(mul(root(5),root(5)),integer(-1))
        self.assertEqual(mul(PHI,PHI),add(PHI,ONE));self.assertEqual(mul(SQRT5,SQRT5),integer(5))
        a,b=0,1
        for n in range(1,101):
            self.assertEqual(power(PHI,n),add(scale(PHI,b),integer(a)))
            a,b=b,a+b
    def test_unitarity(self):
        self.assertEqual(gate_norm(F5),integer(25));self.assertEqual(gate_norm(Q5),integer(25))
        self.assertEqual(gate_norm(G),add(PHI,integer(2)))
    def test_exact_exhaustive(self):
        layers=layers_for(1);inp=(1,1,1,1,1,0,0,0,0,0);a,norm=transfer(layers,10)
        ss,info=discover(a,layers,inp);old,_=discover(a,layers,inp,(0,5,10,15))
        self.assertEqual(len(ss),4);self.assertEqual(len(old),0)
        # 2,002 occupations and exact normalization; independent reference
        # on smaller sample to keep unit test runtime tractable.
        mass=ZERO
        for j,q in enumerate(compositions(5,10)):
            c=coefficient(a,inp,q);self.assertEqual(c,filtered(a,inp,q,ss))
            if j%19==0:self.assertEqual(c,reference(a,inp,q))
            mass=add(mass,scale(mul(c,conj(c)),prod(factorial(x) for x in q)))
        self.assertEqual(mass,power(norm,5))
    def test_even_parity(self):
        layers=layers_for(1,mixer='none');inp=(1,0,0,0,0,1,0,0,0,0);a,norm=transfer(layers,10)
        ss,_=discover(a,layers,inp);self.assertTrue(any(10 in s.phases for s in ss))
        for q in compositions(2,10):self.assertEqual(filtered(a,inp,q,ss),reference(a,inp,q))
    def test_r9_fourth_root_control(self):
        layers=layers_for(1);inp=(1,)*5+(0,)*5;a,_=transfer(layers,10)
        ss,info=discover(a,layers,inp,(0,5,10,15))
        self.assertEqual(info['rejected'],4);self.assertFalse(ss)
if __name__=="__main__":unittest.main()
