import random,unittest
import numpy as np
from axiom_gtc.continuous_heisenberg import compile_continuous,PhaseAngle
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.streamed_affine_state import prepare_streamed_affine
from test_continuous_heisenberg_r21 import dense_reference,dense_expect

class StreamedAffineTest(unittest.TestCase):
    def test_inplace_pair_update_and_certificate(self):
        r=random.Random(243)
        for n in (3,5,8):
            ops=[]
            for j in range(30):
                k=r.randrange(4)
                if k==0:ops.append(("H",r.randrange(n)))
                elif k==1:ops.append(("CX",*r.sample(range(n),2)))
                elif k==2:ops.append(("R",0,r.randrange(1<<n),PhaseAngle.pi(1,7)))
                else:ops.append(("R",r.randrange(1<<n),r.randrange(1<<n),r.uniform(-1,1)))
            basis=r.randrange(1<<n);p=compile_continuous(n,ops)
            reference=dense_reference(n,ops,basis)
            old=prepare_affine(p,basis=basis,max_coefficients=4096)
            for chunk in (1,7,128):
                new=prepare_streamed_affine(p,basis=basis,max_coefficients=4096,chunk=chunk)
                self.assertIsNone(new.refusal)
                self.assertTrue(np.array_equal(new.real,old.real))
                self.assertTrue(np.array_equal(new.imag,old.imag))
                for j in range(4):
                    x,z=r.randrange(1<<n),r.randrange(1<<n)
                    ret=new.expectation(x,z)
                    exact=dense_expect(reference,x,z)
                    self.assertLessEqual(ret["lower"]-2e-12,exact)
                    self.assertGreaterEqual(ret["upper"]+2e-12,exact)
                    self.assertTrue(ret["admitted"])

    def test_fallback_and_limits(self):
        p=compile_continuous(6,[("RY",j,.3) for j in range(6)])
        self.assertEqual(prepare_streamed_affine(p,max_coefficients=4).route,"affine_sparse")
        self.assertIsNotNone(prepare_streamed_affine(p,max_work=1).refusal)
        with self.assertRaises(ValueError):prepare_streamed_affine(p,chunk=0)
if __name__=="__main__":unittest.main()
