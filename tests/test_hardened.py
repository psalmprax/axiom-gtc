import itertools
import math
import random
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from axiom_gtc import *

class HardenedTests(unittest.TestCase):
    def test_exact_budget(self):
        with self.assertRaises(ValueError): matmul([[2**3000]],[[2**3000]])
        with self.assertRaises(ValueError): matmul([[1,2]],[[1],[2]],max_multiplications=1)
        with self.assertRaises(ValueError): chain_plan(itertools.repeat(1))
        with self.assertRaises(ValueError): chain_plan([1,100001])
        with self.assertRaises(ValueError): crt([1,1],[2**4095,3])
        with self.assertRaises(ValueError): valuation(2**4096,2)
    def test_plan_constraint(self):
        self.assertEqual(chain_plan([1024,8,1024,8],max_intermediate_entries=8192).tree,(0,(1,2)))
        with self.assertRaises(ValueError): chain_plan([8,1,8],max_intermediate_entries=8)
    def test_constrained_exhaustive(self):
        def brute(d,cap):
            if d[0]*d[-1]>cap: return math.inf
            if len(d)==2: return 0
            return min(brute(d[:k+1],cap)+brute(d[k:],cap)+d[0]*d[k]*d[-1] for k in range(1,len(d)-1))
        for d in itertools.product(range(1,4),repeat=5):
            for cap in (2,4,9):
                expected=brute(d,cap)
                if expected==math.inf:
                    with self.assertRaises(ValueError): chain_plan(d,max_intermediate_entries=cap)
                else: self.assertEqual(chain_plan(d,max_intermediate_entries=cap).multiplications,expected)
    def test_range_crt(self):
        for x in range(-60,61):
            self.assertEqual(crt_recover([x%3,x%5],[3,5],x-7,x+7),x)
        for lo,hi in ((3,2),(3,4),(0,30)):
            with self.assertRaises(ValueError): crt_recover([2,2],[3,5],lo,hi)
    def test_certified_interval(self):
        self.assertEqual(planar_cost_interval([(0,0),(3,0),(0,4)],4),(12,12))
        with localcontext() as ctx:
            ctx.prec=100
            for d in (2,3,7,128,1009):
                for x,y in ((1,1),(3,7),(1,9)):
                    lo,hi=planar_cost_interval([(0,0),(x,y)],d,precision=64)
                    q=Decimal(x*x+y*y).sqrt()*Decimal(d).ln()/Decimal(2).ln()
                    decimal=lambda f: Decimal(f.numerator)/Decimal(f.denominator)
                    self.assertLessEqual(decimal(lo),q)
                    self.assertGreaterEqual(decimal(hi),q)
                    self.assertLess(hi-lo,Fraction(1,2**55))
    def test_geometry_tiny(self):
        tiny=Fraction(1,2**70)
        self.assertEqual(planar_cost_interval([(0,0),(tiny,0)],precision=80),(tiny,tiny))
        with self.assertRaises(ArithmeticError): planar_shared_bit_cost([(0,0),(tiny,0)])
        with self.assertRaises(ValueError): planar_cost_interval(itertools.repeat((0,0)))
        with self.assertRaises(ValueError): planar_cost_interval([(0,0)],2**64)
    def test_tensor_matrix(self):
        rng=random.Random(310)
        for m,k,n in itertools.product(range(1,4),repeat=3):
            a=[[rng.randint(-3,3) for _ in range(k)] for _ in range(m)]
            b=[[rng.randint(-3,3) for _ in range(n)] for _ in range(k)]
            t=contract(Tensor((m,k),sum(a,[])),Tensor((k,n),sum(b,[])),[1],[0])
            self.assertEqual(t.shape,(m,n)); self.assertEqual(t.data,tuple(sum(matmul(a,b),[])))
    def test_tensor_multiple_axes(self):
        a=Tensor((2,3,4),range(24)); b=Tensor((4,2,3),range(24))
        out=contract(a,b,[2,0],[0,1])
        self.assertEqual(out.shape,(3,3))
        for j,k in itertools.product(range(3),repeat=2):
            self.assertEqual(out.at((j,k)),sum(a.at((i,j,l))*b.at((l,i,k)) for i in range(2) for l in range(4)))
    def test_scalar_outer_fraction(self):
        a=Tensor((2,),[Fraction(1,3),2]); b=Tensor((2,),[3,4])
        self.assertEqual(contract(a,b,[0],[0]),Tensor((),[9]))
        self.assertEqual(contract(a,b,[],[]),Tensor((2,2),[1,Fraction(4,3),6,8]))
        self.assertEqual(contract(Tensor((),[2]),b,[],[]),Tensor((2,),[6,8]))
    def test_tensor_bad(self):
        a=Tensor((2,),[1,2]); b=Tensor((3,),[1,2,3])
        for args in ((a,b,[0],[0]),(a,b,[0,0],[0,0]),(a,b,[-1],[0]),(a,b,[True],[0])):
            with self.assertRaises(ValueError): contract(*args)
        with self.assertRaises(ValueError): contract(a,b,[],[],max_multiplications=5)
        with self.assertRaises(ValueError): Tensor((1000,1000),[])
        with self.assertRaises(ValueError): Tensor((2,),[1])
        with self.assertRaises(ValueError): Tensor((2,),itertools.repeat(1))
        with self.assertRaises(IndexError): a.at((-1,))
    def test_modular_rank(self):
        for p in (2,3,5,7):
            for a,b,c,d in itertools.product(range(-1,3),repeat=4):
                expected=2 if (a*d-b*c)%p else int(any(x%p for x in (a,b,c,d)))
                self.assertEqual(finite_field_rank([[a,b],[c,d]],p),expected)
    def test_smith(self):
        self.assertEqual(smith_invariants([[2,4],[6,8]]),(2,4))
        self.assertEqual(smith_invariants([[1,0],[0,8]]),(1,8))
        self.assertEqual(smith_invariants([[0,0,0],[0,0,0]]),(0,0))
        self.assertEqual(smith_invariants([[0,2],[0,4]]),(2,0))
        for a,b,c,d in itertools.product(range(-2,3),repeat=4):
            g=math.gcd(a,b,c,d); det=abs(a*d-b*c)
            self.assertEqual(smith_invariants([[a,b],[c,d]]),(g,det//g if g else 0))
    def test_smith_unimodular(self):
        rng=random.Random(311)
        for _ in range(100):
            a=[[2,0,0],[0,6,0],[0,0,30]]
            for _ in range(10):
                i,j=rng.sample(range(3),2); k=rng.randint(-3,3)
                a[i]=[x+k*y for x,y in zip(a[i],a[j])]
            self.assertEqual(smith_invariants(a),(2,6,30))
    def test_modular_bad(self):
        with self.assertRaises(ValueError): finite_field_rank([[1]],4)
        with self.assertRaises(ValueError): finite_field_rank([[1]],2,max_operations=0)
        with self.assertRaises(TypeError): smith_invariants([[Fraction(1,2)]])
        with self.assertRaises(ValueError): smith_invariants([[1]],max_minor_work=0)
