"""Dense small-system and actual root-family affine sampling controls."""
import importlib.util,json,unittest
from pathlib import Path
import numpy as np
from axiom_gtc.css_code_sector import CSSCode,CSSCodeSector
from axiom_gtc.css_affine_observables import sample_z,pauli_expectation
D=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('affine_bench',D/'benchmarks/qec64_affine_observables_benchmark.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)

class AffineObservableTests(unittest.TestCase):
    def test_all_small_physical_pauli_expectations(self):
        for code in (CSSCode(3,(),(3,6),7,1),CSSCode(3,(3,6),(),1,7)):
            for frame in ((0,0),(3,5),(7,7)):
                s=CSSCodeSector(code,np.array([.6,.8j]));s.pauli(*frame)
                v=np.array([s.amplitude(i) for i in range(8)])
                for x in range(8):
                    for z in range(8):
                        transformed=np.zeros(8,complex);phase=1j**((x&z).bit_count()%4)
                        for i,c in enumerate(v):transformed[i^x]=phase*(-1)**((i&z).bit_count()%2)*c
                        self.assertAlmostEqual(abs(pauli_expectation(s,x,z)-np.vdot(v,transformed)),0,places=12)
    def test_affine_samples_match_independent_reference(self):
        for code in (CSSCode(3,(3,6),(),1,7),b.code()):
            s=CSSCodeSector(code,[.6,.8j]);s.pauli(3,5)
            a=sample_z(s,5000,seed=12);ref=b.loop_reference(s,5000,12)
            np.testing.assert_array_equal(a,ref)
            self.assertTrue(all(code.branch(int(x)^s.x) is not None for x in a))
            self.assertTrue(all(abs(s.amplitude(int(x)))>0 for x in a))
    def test_target_support_and_domain(self):
        c=b.code();self.assertEqual(c.basis_support,8388608)
        s=CSSCodeSector(c,np.array([.6,.8j]))
        with self.assertRaises(ValueError):s.materialize()
        with self.assertRaises(ValueError):sample_z(s,1000001)
        with self.assertRaises(ValueError):sample_z(s,10,seed=-1)
        with self.assertRaises(ValueError):pauli_expectation(s,1<<64)
        self.assertEqual(len(sample_z(s,64)),64)
    def test_matched_receipt(self):
        d=json.loads((D/'benchmarks/qec64-root-affine-observables.json').read_text())
        self.assertEqual(d['basis_support'],8388608)
        self.assertTrue(d['no_full_materialization'])
        self.assertEqual(len(d['matched_sample_trials']),3)
        self.assertTrue(all(r['samples']==r['matching_samples']==100000 for r in d['matched_sample_trials']))
        self.assertEqual(d['matched_Pauli_expectations'],512)
        self.assertLess(d['max_expectation_error'],1e-12)
if __name__=='__main__':unittest.main()
