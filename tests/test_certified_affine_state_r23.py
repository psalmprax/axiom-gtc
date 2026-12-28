import random,unittest,math
from fractions import Fraction as F
import numpy as np
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.continuous_heisenberg import compile_continuous,PhaseAngle
from test_continuous_heisenberg_r21 import dense_reference,dense_expect

class CertifiedAffineStateTest(unittest.TestCase):
    def assert_bound(self,result,ref):
        self.assertLessEqual(result["lower"]-2e-12,ref)
        self.assertGreaterEqual(result["upper"]+2e-12,ref)

    def test_random_dense_and_sparse_certificates(self):
        r=random.Random(92123)
        for n in (3,5,7):
            for j in range(5):
                ops=[]
                for i in range(24):
                    k=r.randrange(5)
                    if k==0:ops.append(("H",r.randrange(n)))
                    elif k==1:ops.append(("S",r.randrange(n)))
                    elif k==2:ops.append(("CX",*r.sample(range(n),2)))
                    else:ops.append(("R",r.randrange(1<<n),r.randrange(1<<n),r.uniform(-1.5,1.5)))
                b=r.randrange(1<<n);p=compile_continuous(n,ops)
                v=dense_reference(n,ops,b)
                for cap in (4,1<<n):
                    state=prepare_affine(p,basis=b,max_coefficients=cap)
                    for _ in range(4):
                        x,z=r.randrange(1<<n),r.randrange(1<<n)
                        result=state.expectation(x,z)
                        self.assert_bound(result,dense_expect(v,x,z))
                        if cap==1<<n:self.assertTrue(result["admitted"])

    def test_64wire_exact_affine_support(self):
        n=64;mask=(1<<64)-1
        p=compile_continuous(n,[("R",mask,0,PhaseAngle.pi(1,3)),("R",0,1,PhaseAngle.pi(1,7))])
        state=prepare_affine(p,max_coefficients=2)
        self.assertEqual(len(state.generators),1)
        self.assertEqual(state.peak_coefficients,2)
        self.assert_bound(state.expectation(0,1),.5)
        self.assertEqual(state.expectation(1,0)["lower"],0.)
        self.assertEqual(state.expectation(1,0)["upper"],0.)

    def test_truncation_and_refusal(self):
        ops=[("RY",i,math.pi/2) for i in range(12)]
        p=compile_continuous(12,ops)
        s=prepare_affine(p,max_coefficients=4,stop_error=.1)
        self.assertIsNotNone(s.refusal)
        self.assertFalse(s.expectation(0,1)["admitted"])
        self.assertFalse(prepare_affine(p,max_coefficients=4,sparse_fallback=False).expectation(0,1)["admitted"])
        s=prepare_affine(p,max_coefficients=4096)
        self.assertTrue(s.expectation(0,1)["admitted"])
        self.assert_bound(s.expectation(0,1),0.)

    def test_budget_and_basis_signs(self):
        p=compile_continuous(2,[("R",1,2,PhaseAngle.pi(1,4)),("CZ",0,1)])
        s=prepare_affine(p,basis=3,max_coefficients=2)
        v=dense_reference(2,[("R",1,2,PhaseAngle.pi(1,4)),("CZ",0,1)],3)
        for x,z in [(0,3),(1,1),(3,2)]:self.assert_bound(s.expectation(x,z),dense_expect(v,x,z))
        self.assertIsNotNone(prepare_affine(p,max_work=1).refusal)

if __name__=="__main__":unittest.main()
