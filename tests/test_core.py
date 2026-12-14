import itertools
import random
import unittest
from fractions import Fraction
from axiom_gtc import *

class CoreTests(unittest.TestCase):
    def test_chain_example(self):
        self.assertEqual(chain_plan([1024,8,1024,8]).multiplications,131072)
    def test_chain_exhaustive(self):
        def brute(d):
            if len(d)==2: return 0
            return min(brute(d[:k+1])+brute(d[k:])+d[0]*d[k]*d[-1] for k in range(1,len(d)-1))
        for d in itertools.product(range(1,4),repeat=5):
            self.assertEqual(chain_plan(d).multiplications,brute(d))
    def test_chain_execution(self):
        rng=random.Random(310)
        for _ in range(50):
            dims=[rng.randint(1,4) for _ in range(4)]
            a,b,c=[[[rng.randint(-5,5) for _ in range(n)] for _ in range(m)] for m,n in zip(dims,dims[1:])]
            self.assertEqual(execute_chain([a,b,c])[0],matmul(matmul(a,b),c))
    def test_fraction(self):
        self.assertEqual(matmul([[Fraction(1,3)]],[[3]]),[[1]])
    def test_single_matrix(self):
        self.assertEqual(execute_chain([[[1,2]]],max_multiplications=0)[0],[[1,2]])
    def test_invalid_chain(self):
        for d in ([],[1],[1,0],[1,-1],list(range(1,131))):
            with self.assertRaises(ValueError): chain_plan(d)
        with self.assertRaises(TypeError): chain_plan([True,1])
        with self.assertRaises(ValueError): execute_chain([[[1,2]],[[1,2]]])
        with self.assertRaises(ValueError): execute_chain([[[1]],[[2]]],max_multiplications=0)
        with self.assertRaises(ValueError): matmul([[1,2],[3]],[[1]])
        with self.assertRaises(TypeError): matmul([[1.0]],[[1]])
    def test_valuation(self):
        self.assertEqual(valuation(Fraction(12,25),2),2)
        self.assertEqual(valuation(Fraction(12,25),5),-2)
        self.assertEqual(valuation(-72,3),2)
        self.assertEqual(padic_abs(0,2),0)
    def test_product_formula(self):
        for q in (Fraction(72),Fraction(-30,49),Fraction(1,125)):
            result=abs(q)
            for p in (2,3,5,7): result*=padic_abs(q,p)
            self.assertEqual(result,1)
    def test_bad_valuation(self):
        for p in (0,1,4,9,2**31):
            with self.assertRaises(ValueError): valuation(1,p)
        with self.assertRaises(ValueError): valuation(0,2)
        with self.assertRaises(TypeError): valuation(1.0,2)
    def test_crt(self):
        mod=[1009,1013,1019]
        expected=123456*789
        x,m=crt([expected%p for p in mod],mod)
        self.assertEqual(x,expected)
        self.assertLess(x,m)
        self.assertEqual(crt([-1,2],[3,5]),(2,15))
    def test_crt_exhaustive(self):
        for x in range(105): self.assertEqual(crt([x%p for p in [3,5,7]],[3,5,7]),(x,105))
    def test_bad_crt(self):
        for a,p in (([],[]),([1],[1]),([1,2],[4,6]),([1],[2,3])):
            with self.assertRaises(ValueError): crt(a,p)
    def test_triangle(self):
        self.assertEqual(planar_shared_bit_cost([(0,0),(3,0),(0,4)]),6)
        self.assertEqual(planar_shared_bit_cost([(0,0),(3,0),(0,4)],4),12)
    def test_hull_invariance(self):
        self.assertEqual(planar_shared_bit_cost([(0,0),(2,0),(2,2),(0,2),(1,1),(0,0)]),4)
        self.assertEqual(planar_shared_bit_cost([(3,4),(0,0),(1.5,2)]),5)
        self.assertEqual(planar_shared_bit_cost([(0,0)]),0)
    def test_invalid_geometry(self):
        for pts in ([],[(float('nan'),0)],[(float('inf'),0)]):
            with self.assertRaises(ValueError): planar_shared_bit_cost(pts)
        with self.assertRaises(ValueError): planar_shared_bit_cost([(0,0)],0)

if __name__ == '__main__': unittest.main()
