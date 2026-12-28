import unittest
try:import ldpc,stim
except ImportError:ldpc=None
import numpy as np
from axiom_gtc.external_bicycle_qec import translation_parallel_extraction
from axiom_gtc.independent_stim_memory import export_stim_memory,split_projection
from axiom_gtc.adaptive_detector_portfolio import AdaptiveDetectorPortfolio
from axiom_gtc.information_css_schedule import event_signatures
def intval(r):return int.from_bytes(np.packbits(r,bitorder="little").tobytes(),"little")
@unittest.skipIf(ldpc is None,"optional external QEC libraries")
class TestPortfolio(unittest.TestCase):
    def test_exact_input_binding_and_candidate_validity(self):
        s,r,_=translation_parallel_extraction("shear8",ancillas=64,redundant=True,seed=0)
        p={"cnot":.002,"idle":.002,"prep":.002,"readout":.002,"correlated_idle":0.}
        j=export_stim_memory(s,"X",3,p);sp=export_stim_memory(s,"X",3,p,joint=False)
        d,l=j.circuit.compile_detector_sampler(seed=991).sample(16,separate_observables=True)
        sd=d[:,split_projection(j,sp)];es=event_signatures(s)
        for pol in ("fast","accurate"):
            dec=AdaptiveDetectorPortfolio(s,r,"X",3,p,policy=pol,events=es)
            for x,y in zip(sd,d):
                v,valid,_=dec.decode(intval(x),intval(y))
                self.assertTrue(valid);self.assertLess(v,1<<s.code.k)
            self.assertEqual(dec.stats["shots"],16)
            with self.assertRaises(ValueError):dec.decode(1,0)
            with self.assertRaises(ValueError):dec.decode(-1,0)
    def test_invalid_policy(self):
        s,r,_=translation_parallel_extraction("shear8",ancillas=64,redundant=True,seed=0)
        with self.assertRaises(ValueError):AdaptiveDetectorPortfolio(s,r,"X",3,{},policy="unknown")
