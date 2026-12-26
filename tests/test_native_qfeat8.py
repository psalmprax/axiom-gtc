import platform,unittest
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures
from axiom_gtc.quantum_feature_adjoint import AdjointQuantumFeatures
from axiom_gtc.native_qfeat8 import NativeQuantumFeatures

@unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux native artifact")
class NativeQFeatTests(unittest.TestCase):
    def test_features_and_angle_gradients(self):
        r=np.random.default_rng(2027);ref=QuantumFeatures();adj=AdjointQuantumFeatures();native=NativeQuantumFeatures()
        for n in (1,9,47):
            x=r.normal(size=(n,8));t=r.normal(size=16);u=r.normal(size=(n,23))
            np.testing.assert_allclose(native.features(x,t),ref.features(x,t),atol=2e-14,rtol=0)
            np.testing.assert_allclose(native.features(x,t,.05),ref.features(x,t,.05),atol=2e-14,rtol=0)
            dx,dt=native.joint_gradient(x,t,u)
            np.testing.assert_allclose(dt,adj.shift_gradient(x,t,u),atol=1e-12,rtol=1e-12)
            # Direct independent finite differences through original feature engine.
            for i,j in [(0,0),(n-1,4),(n//2,7)]:
                h=1e-6;y=x.copy();y[i,j]+=h;plus=np.sum(ref.features(y,t)*u)
                y[i,j]-=2*h;minus=np.sum(ref.features(y,t)*u)
                self.assertAlmostEqual(dx[i,j],(plus-minus)/(2*h),places=7)
            for j in (0,7,8,15):
                h=1e-6;y=t.copy();y[j]+=h;plus=np.sum(ref.features(x,y)*u)
                y[j]-=2*h;minus=np.sum(ref.features(x,y)*u)
                self.assertAlmostEqual(dt[j],(plus-minus)/(2*h),places=7)
        with self.assertRaises(ValueError):native.joint_gradient(x,t,np.ones((n,22)))
