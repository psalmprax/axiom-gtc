import unittest
from prime_photon import *
class Tests(unittest.TestCase):
    def test_cyclotomic(self):
        self.assertEqual(cyclotomic(6),(1,-1,1))
        self.assertEqual(cyclotomic(7),(1,)*7)
        self.assertEqual(reduce_root([1]*15,15),(0,)*8)
    def test_crt(self):
        for a,b in [(2,3),(3,5),(5,7),(4,9)]:
            for j in range(a*b):
                for k in range(a*b):self.assertEqual(crt_exponent(j,k,a,b),j*k%(a*b))
        with self.assertRaises(ValueError):crt_exponent(1,1,2,4)
    def test_exhaustive(self):
        for n,order in [(6,3),(10,2),(15,3)]:
            f=Fourier(orbit_input(n,order));self.assertEqual(f.order,order)
            for q in compositions(order,n):
                ref=permanent_reference(n,f.ins,occupations(q))
                self.assertEqual(f.coefficient(q),ref)
                self.assertEqual(f.coefficient(q,False),ref)
    def test_multiaxis_constraints(self):
        f=Fourier(orbit_input(12,6))
        for q in compositions(6,12):
            constraints=f.prime_residue_constraints(q)
            self.assertEqual(len(constraints),2)
            self.assertEqual(f.suppressed(q),any(v for _,v in constraints))
        self.assertEqual(Fourier((1,1,1,0,0,0)).prime_residue_constraints((3,0,0,0,0,0)),())
    def test_prime_and_shuffle(self):
        self.assertEqual(Fourier((1,1,1,0,0,0,0)).order,1)
        self.assertEqual(Fourier((1,1,1,0,0,0)).order,1)
        self.assertEqual(Fourier((1,)*7).order,7)
    def test_multiplicity(self):
        f=Fourier((2,0,2,0))
        for q in compositions(4,4):
            self.assertEqual(f.coefficient(q),permanent_reference(4,f.ins,occupations(q)))
    def test_invalid(self):
        with self.assertRaises(ValueError):Fourier((1,-1))
        with self.assertRaises(ValueError):Fourier((1,0)).coefficient((0,0))
if __name__=="__main__":unittest.main()
