import unittest,math
import numpy as np
from axiom_gtc.nullspace_cli import run
from axiom_gtc.analytic_pauli_trie import AnalyticTrie
from axiom_gtc.native_qfeat8 import NativeQuantumFeatures
class R12Test(unittest.TestCase):
    def test_ring_cli(self):
        n=64;terms=[(1,1<<i|1<<((i+1)%n),0) for i in range(n)];r=run({'qubits':n,'terms':terms,'indices':[0,1,3],'times':[.07]})
        self.assertEqual(r['route']['route'],'R12-hierarchical-nullspace');self.assertEqual(r['certificate']['total_nullity'],1);self.assertEqual(r['times'][0]['amplitudes'][1],[1,0.,0.]);self.assertAlmostEqual(r['times'][0]['amplitudes'][0][1],math.cos(.07)**64+math.sin(.07)**64)
    def test_gradient(self):
        q=AnalyticTrie();n=NativeQuantumFeatures();rng=np.random.default_rng(12828);x=rng.normal(size=(13,8));theta=rng.normal(size=16);u=rng.normal(size=(13,23));f,dx,dt=q.evaluate(x,theta,u);rx,rt=n.joint_gradient(x,theta,u);np.testing.assert_allclose(f,n.features(x,theta),atol=1e-12,rtol=0);np.testing.assert_allclose(dx,rx,atol=1e-12,rtol=0);np.testing.assert_allclose(dt,rt,atol=1e-11,rtol=0)
