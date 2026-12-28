"""Optional independent small and actual CSS circuit checks."""
import unittest
try:import stim
except ImportError:stim=None
from axiom_gtc.independent_stim_memory import export_stim_memory,split_projection,projected_dem_marginals
from axiom_gtc.external_bicycle_qec import translation_parallel_extraction
from axiom_gtc.correlated_detector_qec import detector_view
from axiom_gtc.information_css_schedule import event_signatures
import numpy as np
ZERO={k:0. for k in ("cnot","prep","readout","idle","correlated_idle")}
def integer(row):return int.from_bytes(np.packbits(row,bitorder="little").tobytes(),"little")
@unittest.skipIf(stim is None,"optional Stim")
class TestIndependentStim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s,cls.r,_=translation_parallel_extraction("shear8",ancillas=64,redundant=True,seed=0)
        cls.events=event_signatures(cls.s)
    def test_native_single_fault_and_terminal(self):
        for axis in ("X","Z"):
            v=detector_view(self.s,self.r,axis,3)
            for e in (self.events[0],self.events[len(self.events)//2],self.events[-1]):
                b=export_stim_memory(self.s,axis,3,ZERO,fault_override=(1,e.location,e.pauli))
                d,l=b.circuit.compile_detector_sampler(seed=3).sample(1,separate_observables=True)
                self.assertEqual((integer(d[0]),integer(l[0])),v.error_column(e.history,e.joint,1))
            for q in (0,self.s.n-1):
                b=export_stim_memory(self.s,axis,3,ZERO,final_fault=q)
                d,l=b.circuit.compile_detector_sampler(seed=3).sample(1,separate_observables=True)
                self.assertEqual((integer(d[0]),integer(l[0])),v.readout_column(q))
    def test_projected_model(self):
        p={**ZERO,"cnot":.002,"idle":.001,"readout":.001,"prep":.001}
        a=export_stim_memory(self.s,"X",2,p);b=export_stim_memory(self.s,"X",2,p,joint=False)
        x=projected_dem_marginals(a.circuit.detector_error_model(),split_projection(a,b));y=projected_dem_marginals(b.circuit.detector_error_model())
        self.assertLess(max(abs(x.get(k,0)-y.get(k,0)) for k in set(x)|set(y)),1e-12)
    def test_refusal(self):
        with self.assertRaises(ValueError):export_stim_memory(self.s,"X",0,ZERO)
        with self.assertRaises(ValueError):export_stim_memory(self.s,"X",1,{**ZERO,"idle":.6})
        with self.assertRaises(ValueError):export_stim_memory(self.s,"X",1,ZERO,final_fault=self.s.n)
        with self.assertRaises(ValueError):export_stim_memory(self.s,"X",1,ZERO,fault_override=(0,self.events[0].location,"INVALID"))
