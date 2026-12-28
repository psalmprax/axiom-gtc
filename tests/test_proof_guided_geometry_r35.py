import unittest
from math import comb
import numpy as np
from axiom_gtc.proof_guided_geometry import ProofGeometry,occupations,symmetric_power,symmetric_generator,verify_split_certificate
from axiom_gtc.occupation_interference_features import OccupationInterferenceFeatures

class ProofGeometryTests(unittest.TestCase):
    def test_exact_refinement_certificate(self):
        for d in (2,3,4):
            for n in (3,5,7):
                g=ProofGeometry(n,d);rng=np.random.default_rng(42)
                g.state=rng.normal(size=g.state.size)+1j*rng.normal(size=g.state.size)
                g.state/=np.linalg.norm(g.state)
                ref=g.amplitudes();g.refine(range(n//2))
                self.assertLess(np.max(abs(ref-g.amplitudes())),1e-12)
                c=g.split_certificates[-1];self.assertEqual(c['columns'],comb(n+d-1,d-1))
                self.assertEqual(c['denominator'],comb(n,n//2))
                self.assertTrue(verify_split_certificate(c))
                self.assertFalse(verify_split_certificate({**c,'sha256':'0'*64}))
                self.assertFalse(verify_split_certificate({**c,'denominator':-1}))
                # Independent Vandermonde summation over left occupation possibilities.
                for z in occupations(n,d):
                    total=0
                    for x in occupations(n//2,d):
                        if any(a>b for a,b in zip(x,z)):continue
                        prod=1
                        for a,b in zip(x,z):prod*=comb(b,a)
                        total+=prod
                    self.assertEqual(total,c['denominator'])

    def test_generator_vs_recurrence(self):
        rng=np.random.default_rng(43)
        from scipy.linalg import expm
        for d in (2,3,4):
            for n in (2,4,7):
                u,_=np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))
                x=symmetric_power(u,n);y=expm(1j*symmetric_generator(u,n).toarray())
                self.assertLess(np.max(abs(x-y)),1e-11)

    def test_reject_without_mutation(self):
        a=ProofGeometry(8,2,max_entries=10)
        before=a.state.copy()
        for op in (("collective",(0,2,4,6),np.eye(2)),("phase",(1,),0,1e308,1e308),
                   ("phase",(1,),0,1j,0),("collective",(0,),np.ones((2,2))),("bad",)):
            with self.assertRaises((ValueError,MemoryError)):a.apply(op)
            self.assertEqual(a.groups,[tuple(range(8))])
            np.testing.assert_array_equal(a.state,before)
        with self.assertRaises(ValueError):symmetric_generator(np.ones((2,2)),3)

    def test_feature_gradients(self):
        rng=np.random.default_rng(35335);x=rng.normal(size=(4,8));theta=rng.normal(size=16);u=rng.normal(size=(4,23))
        for n,d in ((14,2),(4,3),(32,2),(7,3),(4,4)):
            f=OccupationInterferenceFeatures(n,d);dx,dt=f.joint_gradient(x,theta,u)
            for arr,grad in ((x,dx),(theta,dt)):
                for idx in np.ndindex(arr.shape):
                    old=arr[idx];arr[idx]=old+1e-6;p=np.sum(f.features(x,theta)*u)
                    arr[idx]=old-1e-6;m=np.sum(f.features(x,theta)*u);arr[idx]=old
                    self.assertAlmostEqual((p-m)/2e-6,grad[idx],places=6)

if __name__=="__main__":unittest.main()

class RouterTests(unittest.TestCase):
    def test_auto_finite_and_gaussian(self):
        from fractions import Fraction
        from axiom_gtc.proof_geometry_router import execute_geometry
        u=np.array([[1,1],[1,-1]])/np.sqrt(2)
        a=execute_geometry("finite-exchangeable",16,[("collective",range(16),u),("collective",(0,),u)],local_dimension=2)
        b=ProofGeometry(16,2)
        b.collective(range(16),u);b.collective((0,),u)
        self.assertLess(np.max(abs(a.state-b.state)),1e-10)
        self.assertIn((16,"generator"),a.route_trace)
        self.assertIn((1,"recurrence"),a.route_trace)
        g=execute_geometry("rational-gaussian",1,[("symplectic",(0,),[[2,0],[0,Fraction(1,2)]])])
        self.assertTrue(g.pure_certificate())
        self.assertEqual(g.photon_number(0),Fraction(9,16))
        with self.assertRaises(ValueError):execute_geometry("rational-gaussian",1,[("phase",(0,),1,0,0)])
