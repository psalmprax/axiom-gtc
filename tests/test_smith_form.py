"""Verify native certificates independently, not by comparing transform choices."""
import itertools
import os
import random
import unittest
from fractions import Fraction
from axiom_gtc import NativeEngine, IsolatedNativeEngine, smith_invariants


def mul(a,b):
    return tuple(tuple(sum(x*y for x,y in zip(row,col)) for col in zip(*b)) for row in a)


def det(a):
    a=[list(map(Fraction,row)) for row in a]
    result=Fraction(1)
    for i in range(len(a)):
        k=next((k for k in range(i,len(a)) if a[k][i]),None)
        if k is None: return 0
        if k!=i:
            a[i],a[k]=a[k],a[i]
            result=-result
        pivot=a[i][i]
        result*=pivot
        for k in range(i+1,len(a)):
            q=a[k][i]/pivot
            for j in range(i,len(a)): a[k][j]-=q*a[i][j]
    return result


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class SmithFormTests(unittest.TestCase):
    def setUp(self):
        self.engine=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])

    def check_form(self,a,certificate):
        d,u,v=certificate
        self.assertEqual(mul(mul(u,a),v),d)
        self.assertEqual(abs(det(u)),1)
        self.assertEqual(abs(det(v)),1)
        self.assertTrue(all(x==0 for i,row in enumerate(d) for j,x in enumerate(row) if i!=j))
        diagonal=tuple(d[i][i] for i in range(min(len(a),len(a[0]))))
        self.assertTrue(all(x>=0 for x in diagonal))
        self.assertTrue(all((y%x==0 if x else y==0) for x,y in zip(diagonal,diagonal[1:])))
        return diagonal

    def test_exhaustive_small(self):
        for a,b,c,d in itertools.product(range(-2,3),repeat=4):
            mat=((a,b),(c,d))
            self.assertEqual(self.check_form(mat,self.engine.smith_form(mat)),smith_invariants(mat))

    def test_random_rectangular(self):
        rng=random.Random(921)
        for _ in range(300):
            m,n=rng.randint(1,5),rng.randint(1,5)
            a=[[rng.randint(-30,30) for _ in range(n)] for _ in range(m)]
            self.assertEqual(self.check_form(a,self.engine.smith_form(a)),smith_invariants(a,max_minor_work=10_000_000))

    def test_larger_and_rank_deficient(self):
        rng=random.Random(711)
        for m,n,r in [(12,15,3),(15,12,4),(32,32,1),(32,1,1),(1,32,1),(9,9,0)]:
            left=[[rng.randrange(-5,6) for _ in range(r)] for _ in range(m)]
            right=[[rng.randrange(-5,6) for _ in range(n)] for _ in range(r)]
            a=tuple(tuple(sum(left[i][k]*right[k][j] for k in range(r)) for j in range(n)) for i in range(m))
            diag=self.check_form(a,self.engine.smith_form(a,max_operations=10_000_000))
            self.assertLessEqual(sum(x!=0 for x in diag),r)
        for a in ([[6,0],[0,10]], [[-6,0,0],[0,-10,0]],[[0]],[[2**4095]]):
            self.check_form(a,self.engine.smith_form(a))

    def test_rejections(self):
        for a in ([],[[1],[2,3]],[[Fraction(1,2)]],[[True]],[[2**4096]],[[0]*33]):
            with self.assertRaises((ValueError,TypeError)): self.engine.smith_form(a)
        with self.assertRaises(ValueError): self.engine.smith_form([[6,0],[0,10]],max_operations=0)
        # True certificate coefficient can exceed the configured bound.
        with self.assertRaises(ValueError): self.engine.smith_form([[2**4095,0],[0,2**4095-1]])

    def test_worker(self):
        engine=IsolatedNativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
        a=[[6,0,9],[0,10,5]]
        self.assertEqual(self.check_form(a,engine.smith_form(a)),smith_invariants(a))
        with self.assertRaises(ValueError): engine.smith_form(a,max_operations=0)
