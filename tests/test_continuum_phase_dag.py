import importlib.util
import unittest
from pathlib import Path
import numpy as np
from axiom_gtc.continuum_phase_features import (ContinuumPhaseFeatures,WideContinuumPhaseFeatures,
    WIDE_MASKS,WIDE_ANGLES,WIDE_OBS)
from axiom_gtc.continuum_phase_dag import PhaseProductDAG
from axiom_gtc.geometric_phase_chart import PhaseChart

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so'


class WideDAGTests(unittest.TestCase):
    def test_wide_physical_chart_and_tied_parameters(self):
        rng=np.random.default_rng(128114)
        e=WideContinuumPhaseFeatures()
        x=rng.uniform(-1,1,(12,8));theta=rng.normal(size=16)
        a=e.angles(x,theta);actual=e.features(x,theta)
        for angles,expected in zip(a,actual):
            c=PhaseChart(64,tuple(1<<j for j in range(64)),terms=tuple((m,angles[i]/2) for m,i in zip(WIDE_MASKS,WIDE_ANGLES)))
            self.assertLess(max(abs(v-c.pauli(*obs)[0]) for v,obs in zip(expected,WIDE_OBS)),2e-14)
        up=rng.normal(size=actual.shape);dx,dt=e.joint_gradient(x,theta,up)
        h=1e-5
        for j in range(16):
            delta=np.zeros(16);delta[j]=h
            ref=np.sum((e.features(x,theta+delta)-e.features(x,theta-delta))*up)/(2*h)
            self.assertLess(abs(dt[j]-ref),3e-7)
        for j in range(8):
            delta=np.zeros_like(x);delta[:,j]=h
            ref=np.sum((e.features(x+delta,theta)-e.features(x-delta,theta))*up,axis=1)/(2*h)
            self.assertLess(np.max(abs(dx[:,j]-ref)),3e-7)

    def test_dag_native_and_zero_factors(self):
        rng=np.random.default_rng(83721)
        a=np.concatenate((rng.normal(size=(64,16)),np.zeros((1,16)),np.full((1,16),np.pi/2)))
        u=rng.normal(size=(len(a),23))
        for engine in (ContinuumPhaseFeatures(),WideContinuumPhaseFeatures()):
            p=engine.plan;d=PhaseProductDAG(p)
            base,grad=p.evaluate(a,u);q,g=d.evaluate(a,u)
            self.assertLess(len(d.nodes),len(p.nodes))
            self.assertLess(np.max(abs(base-q)),3e-14)
            self.assertLess(np.max(abs(grad-g)),4e-13)
            if LIB.exists():
                q,g=PhaseProductDAG(p,LIB).evaluate(a,u)
                self.assertLess(np.max(abs(base-q)),3e-14)
                self.assertLess(np.max(abs(grad-g)),4e-13)

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None,'optional torch')
    def test_torch_autograd_gradcheck(self):
        import torch
        from axiom_gtc.continuum_phase_torch import _ExactFeatureFunction
        for e in (ContinuumPhaseFeatures(library=LIB),WideContinuumPhaseFeatures(library=LIB)):
            x=torch.rand((2,8),dtype=torch.float64,requires_grad=True)
            th=torch.randn((16,),dtype=torch.float64,requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(lambda X,T:_ExactFeatureFunction.apply(X,T,e),(x,th),
                eps=1e-6,atol=2e-6,rtol=2e-4))

if __name__=='__main__':unittest.main()
