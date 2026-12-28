import os
from pathlib import Path
import unittest
import numpy as np
from axiom_gtc.continuum_phase_features import (PhasePolynomial,ContinuumPhaseFeatures,
    ClassicalTrigFeatures,MASKS,OBS,compile_features)
from axiom_gtc.geometric_phase_chart import PhaseChart

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so'


def dense(a,masks=MASKS,obs=OBS,n=8):
    # Independent statevector amplitudes and physical Pauli operators.
    words=np.arange(1<<n)
    chars=np.array([[(-1)**((j&m).bit_count()%2) for j in range(1<<n)] for m in masks])
    state=np.exp(.5j*a@chars)/np.sqrt(1<<n)
    return np.array([np.sum(state[:,words^x].conj()*state*
        np.array([(-1)**((j&z).bit_count()%2) for j in range(1<<n)]),axis=1)
        *(1j)**((x&z).bit_count()%4) for x,z in obs]).T.real


class PhaseFeaturesTest(unittest.TestCase):
    def test_dense_and_scalar_chart(self):
        rng=np.random.default_rng(620817)
        a=np.concatenate((rng.normal(size=(64,16)),np.zeros((1,16)),np.ones((1,16))*np.pi/2))
        plan=PhasePolynomial();out=plan.evaluate(a)
        self.assertLess(np.max(abs(out-dense(a))),2e-14)
        for angles,result in zip(a[:8],out[:8]):
            c=PhaseChart(8,tuple(1<<i for i in range(8)),terms=tuple(zip(MASKS,angles/2)))
            self.assertLess(max(abs(v-c.pauli(x,z)[0]) for v,(x,z) in zip(result,OBS)),2e-14)
        self.assertEqual(len(plan.terms),35)
        self.assertEqual(sum(v>0 for v in plan.nullities),4)
        self.assertGreater(np.max(abs(plan.evaluate(a)-PhasePolynomial(interference=False).evaluate(a))),.01)

    def test_native_and_grad(self):
        if not LIB.exists():self.skipTest('optional native library not installed')
        rng=np.random.default_rng(816201);x=rng.uniform(-1,1,(4,8));th=rng.normal(size=16);u=rng.normal(size=(4,23))
        for mode in (True,False):
            a=ContinuumPhaseFeatures(data_edges=mode);b=ContinuumPhaseFeatures(data_edges=mode,library=LIB)
            self.assertLess(np.max(abs(a.features(x,th)-b.features(x,th))),2e-15)
            dx,dt=a.joint_gradient(x,th,u);bx,bt=b.joint_gradient(x,th,u)
            self.assertLess(np.max(abs(dx-bx)),1e-14)
            self.assertLess(np.max(abs(dt-bt)),1e-14)

    def test_finite_difference_all_inputs_and_params(self):
        rng=np.random.default_rng(917765);x=rng.uniform(-.7,.7,(3,8));th=rng.normal(size=16);up=rng.normal(size=(3,23));h=1e-5
        for model in (ContinuumPhaseFeatures(),ContinuumPhaseFeatures(interference=False),ClassicalTrigFeatures()):
            dx,dt=model.joint_gradient(x,th,up)
            f=lambda X,T: float(np.sum(model.features(X,T)*up))
            for i,j in np.ndindex(x.shape):
                step=np.zeros_like(x);step[i,j]=h
                self.assertLess(abs(dx[i,j]-(f(x+step,th)-f(x-step,th))/(2*h)),2e-8)
            for i in range(len(th)):
                step=np.zeros_like(th);step[i]=h
                self.assertLess(abs(dt[i]-(f(x,th+step)-f(x,th-step))/(2*h)),2e-8)

    def test_phase_shift_and_cap(self):
        a=np.random.default_rng(620811).normal(size=(3,16));plan=PhasePolynomial()
        u=np.random.default_rng(620812).normal(size=(3,23))
        _,grad=plan.evaluate(a,u)
        for j in range(16):
            step=np.zeros_like(a);step[:,j]=np.pi/2
            reference=np.sum((plan.evaluate(a+step)-plan.evaluate(a-step))*u,axis=1)/2
            self.assertLess(np.max(abs(reference-grad[:,j])),3e-15)
        with self.assertRaises(ValueError):compile_features(8,MASKS,OBS,max_terms=10)
        with self.assertRaises(ValueError):plan.evaluate(np.full((1,16),np.nan))
        with self.assertRaises(ValueError):PhasePolynomial(4,(1,),((0,16),))
        with self.assertRaises(ValueError):plan.evaluate(np.zeros((1,16)),np.zeros((1,22)))

if __name__=='__main__':unittest.main()
