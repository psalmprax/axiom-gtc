import itertools,random,unittest
from axiom_gtc import SparsePolynomial as Poly

class PolynomialTests(unittest.TestCase):
    def test_exact_oracles(self):
        r=random.Random(63211)
        for dim in (1,2,3,4):
            for w in (1,16,128,1024,4096):
                for _ in range(10):
                    def p():
                        keys=list(itertools.product(range(4),repeat=dim));r.shuffle(keys)
                        return Poly.from_terms(dim,[(e,r.choice((-1,1))*(r.getrandbits(w)|1)) for e in keys[:min(12,len(keys))]])
                    a,b=p(),p();z={}
                    for e,c in a.terms:
                        for f,d in b.terms:
                            key=tuple(x+y for x,y in zip(e,f));z[key]=z.get(key,0)+c*d
                    z=tuple(sorted((k,c) for k,c in z.items() if c))
                    for strategy in (('sparse','auto') if dim==4 and w==4096 else ('sparse','packed','auto')):
                        self.assertEqual(a.multiply(b,strategy=strategy).terms,z)
    def test_bounds_and_closure(self):
        for dim in (1,2,3):
            a=Poly.from_terms(dim,[((0,)*dim,1<<1000),((1,)*dim,-(1<<2000))])
            b=Poly.from_terms(dim,[((0,)*dim,1),((1,)*dim,1)])
            self.assertEqual(a.multiply(b,strategy='packed'),a.multiply(b,strategy='sparse'))
            self.assertEqual(a.multiply(Poly(dim,())),Poly(dim,()))
            self.assertEqual(a.multiply(b).multiply(b),a.multiply(b.multiply(b)))
        a=Poly.from_terms(2,[((0,0),1),((1000000,2000000),-1)])
        b=Poly.from_terms(2,[((0,0),1),((1000000,2000000),1)])
        self.assertEqual(a.multiply(b).terms,(((0,0),1),((2000000,4000000),-1)))
        with self.assertRaises(ValueError):a.multiply(b,strategy='packed')
        with self.assertRaises(ValueError):a.multiply(b,max_pairs=3)
        with self.assertRaises(ValueError):a.multiply(b,max_terms=1)
        with self.assertRaises(ValueError):a.multiply(Poly(1,()))
        x=Poly.from_terms(1,[((0,),255)])
        with self.assertRaises(ValueError):x.multiply(x,max_coefficient_bits=8)
        for bad in ([((),1)], [((0,),True)], [((0,),0)], [((0,),1),((0,),2)]):
            with self.assertRaises((ValueError,TypeError)):Poly.from_terms(1,bad)
