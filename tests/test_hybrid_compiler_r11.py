import unittest
from pathlib import Path
import numpy as np
from axiom_gtc.hybrid_hamiltonian import HybridHamiltonian
from axiom_gtc.hybrid_hamiltonian_cli import run
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel,select_frozen_model
from axiom_gtc.frozen_pauli_readout import FrozenReadout,NativeFrozenReadout
from axiom_gtc.quantum_next_token import QuantumFeatures
ROOT=Path(__file__).resolve().parents[1]
class R11Tests(unittest.TestCase):
    def test_hamiltonian_twisted_phase_and_exact_power(self):
        h=HybridHamiltonian(2,[(1,1,2),(2,2,1)])
        self.assertAlmostEqual(h.amplitude(3,.3).real,np.sin(.3)*np.sin(.6));self.assertEqual(h.power_amplitude(3,2),(-4,0))
        c=run({'qubits':4,'terms':[(1,1,2),(2,2,1),(1,4,0),(2,8,0),(3,12,0)],'indices':[0,1,2,3],'times':[.19],'powers':[4]});self.assertEqual(c['status'],'admitted');self.assertEqual({q['route'] for q in c['certificate']['groups']},{'scalar-square','parity-sector'})
    def test_frozen_expansion_reference(self):
        rng=np.random.default_rng(77);x=rng.uniform(-1,1,(23,8));theta=rng.normal(size=16);w=rng.normal(size=(8,23));ref=QuantumFeatures().features(x,theta)@w.T
        np.testing.assert_allclose(FrozenReadout(theta,w)(x),ref,atol=1e-12,rtol=0)
        try:native=NativeFrozenReadout(theta,w)
        except OSError:return
        np.testing.assert_allclose(native(x),ref,atol=1e-12,rtol=0)
    def test_actual_four_frozen_checkpoints(self):
        rng=np.random.default_rng(81);x=rng.integers(27,size=(2,24));datasets=('qtransformer-checkpoints','qtransformer-native','qtransformer-sparse','qtransformer-sparse-second')
        for folder in datasets:
            path=next((ROOT/'benchmarks/data'/folder).glob('hybrid-matched-*.npz'));p=FrozenCausalModel(path,'compiled');q=FrozenCausalModel(path,'statevector');ref=q(x);np.testing.assert_allclose(p(x),ref,atol=1e-11,rtol=0)
            # prefix causality independent of later tokens, especially sparse anchors.
            changed=x.copy();changed[:,11:]=(changed[:,11:]+7)%27
            np.testing.assert_allclose(p(changed)[:,:11],ref[:,:11],atol=1e-11,rtol=0)
            # Different matrix shape can change float32 BLAS rounding.
            np.testing.assert_allclose(p(x[:,:11]),ref[:,:11],atol=2e-6,rtol=0)
        with self.assertRaises(ValueError):p(np.array([[999]]))
    def test_selector_uses_unlabelled_contexts(self):
        path=next((ROOT/'benchmarks/data/qtransformer-sparse').glob('hybrid-matched-*.npz'));m,receipt=select_frozen_model(path,batch=2,context=8);self.assertEqual(m.route,receipt['route']);self.assertLess(max(receipt['errors'].values()),1e-10)
