import unittest
from compiler import *
class Tests(unittest.TestCase):
    def test_factor_reuse(self):
        spec=dict(domain='gaussian',inputs=(1,1)*32,layers=(tuple((j,j+1,gf.H) for j in range(0,64,2)),))
        p=compile_plan(spec,128)
        self.assertEqual(p.route,'factor');self.assertEqual(len(p.plans),1)
        self.assertEqual(p.coefficient((2,0)*32),gf.GI(1))
        self.assertEqual(p.coefficient((1,1)+(2,0)*31),gf.GI(0));self.assertGreater(p.stats()['cache_hits'],0)
    def test_gaussian_reference(self):
        spec=dict(domain='gaussian',inputs=(1,0)*4,layers=gf.ring_layers(8,4,True))
        q=(1,0)*4;p=compile_plan(spec,16);a=gs.transfer(spec['layers'],8)
        self.assertEqual(p.coefficient(q),gs.permanent_reference(a,spec['inputs'],q))
    def test_frontier_fallback(self):
        spec=dict(domain='gaussian',inputs=(1,1)*4,layers=gf.ring_layers(8,4,True))
        q=(1,1)*4;p=compile_plan(spec,16)
        self.assertEqual(p.route,'frontier')
        expected=compile_plan(spec,16,'permanent').coefficient(q)
        self.assertEqual(p.coefficient(q,cap=1),expected)
        self.assertEqual(p.stats()['exact_fallbacks'],1)
        with self.assertRaises(gf.CapExceeded):compile_plan(spec,16,'frontier').coefficient(q,cap=1)
    def test_cyclotomic(self):
        inp=(1,)*5+(0,)*5;spec=dict(domain='cyclotomic',inputs=inp,layers=cf.layers_for(1))
        p=compile_plan(spec,128);self.assertEqual(p.route,'sym-permanent')
        q=(0,5)+(0,)*8
        self.assertEqual(p.coefficient(q),cf.reference(p.blocks[0][1].a,inp,q))
    def test_fourier_crt(self):
        inp=pf.orbit_input(6,3);spec=dict(domain='fourier',inputs=inp);p=compile_plan(spec,64)
        self.assertEqual(p.route,'fourier-crt');self.assertEqual(p.pair,(2,3))
        for q in pf.compositions(3,6):
            ref=pf.permanent_reference(6,pf.occupations(inp),pf.occupations(q));d=prod(factorial(x) for x in q)
            self.assertEqual(p.coefficient(q),tuple(x//d for x in ref))
    def test_fourier_prime_and_power(self):
        self.assertEqual(compile_plan(dict(domain='fourier',inputs=(1,1,1,0,0,0,0)),128).route,'fourier-raw')
        self.assertEqual(compile_plan(dict(domain='fourier',inputs=pf.orbit_input(16,4)),128).route,'fourier-sym')
    def test_invalid(self):
        p=compile_plan(dict(domain='fourier',inputs=(1,0)),10)
        with self.assertRaises(ValueError):p.coefficient((1,-1))
        self.assertEqual(p.coefficient((0,0)),(0,))
if __name__=="__main__":unittest.main()
