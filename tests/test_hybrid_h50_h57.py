import unittest
import numpy as np
from axiom_gtc.adaptive_tensor import HybridMatrix,discover_lowrank
from axiom_gtc.mps import MatrixProductState
from axiom_gtc.resource_pareto import Measurement,select_pareto
try:import torch
except ImportError:torch=None
class NextTests(unittest.TestCase):
    def test_hybrid(self):
        rng=np.random.default_rng(42);w=rng.integers(-20,21,(64,63),dtype=np.int16);w[:32,2:]=0
        a=HybridMatrix(w);x=rng.integers(-20,21,(7,63),dtype=np.int16)
        np.testing.assert_array_equal(a.apply(x),x.astype(np.int64)@w.astype(np.int64).T)
        self.assertLess(a.storage_bytes,w.nbytes)
        z=rng.normal(size=(32,2))@rng.normal(size=(2,31));p=discover_lowrank(z,relative_tolerance=1e-12)
        self.assertEqual(p.left.shape[1],2);np.testing.assert_allclose(p.reconstruct(),z,atol=1e-12)
    def test_quantum_routing(self):
        h=np.array([[1,1],[1,-1]])/np.sqrt(2);cx=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]])
        z=np.diag([1,-1]);m=MatrixProductState(8,max_bond=8)
        m.one(0,h).distant_two(0,7,cx)
        self.assertAlmostEqual(m.expectation_product({0:z,7:z}).real,1.)
        self.assertAlmostEqual(m.expectation_product({0:z}).real,0.)
        state=m.statevector();ref=np.zeros(256);ref[0]=ref[129]=1/np.sqrt(2);np.testing.assert_allclose(state,ref,atol=1e-12)
    def test_pareto(self):
        a=Measurement('a',1,20,.02);b=Measurement('b',2,10,.01,2.);c=Measurement('c',3,20,.03,3.)
        p,r=select_pareto((a,b,c),max_error=.04);self.assertEqual({x.name for x in p},{'a','b'})
        p,r=select_pareto((a,b,c),max_error=.04,max_joules=3);self.assertEqual([x.name for x in p],['b'])
    @unittest.skipIf(torch is None,'torch optional')
    def test_compressed_training(self):
        from axiom_gtc.compressed_lm import CompressedLM
        torch.manual_seed(42);m=CompressedLM(32,64,16,2,4,8,16)
        x=torch.randint(0,32,(4,12));opt=torch.optim.AdamW(m.parameters(),lr=.01)
        for _ in range(3):
            y=m(x);loss=torch.nn.functional.cross_entropy(y[:,:-1].reshape(-1,32),x[:,1:].reshape(-1));opt.zero_grad();loss.backward();opt.step()
            self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(y.shape,(4,12,32));self.assertEqual(m.embedding.weight.shape,(32,16))
