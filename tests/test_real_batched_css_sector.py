import unittest
import numpy as np
from axiom_gtc.parity_adaptive_css64 import parity_adaptive_css64
from axiom_gtc.batched_css_sector import BatchedCSSSector
from axiom_gtc.real_batched_css_sector import RealBatchedCSSSector

class RealSectorTests(unittest.TestCase):
    def test_exact_specialized_gates_and_promotion(self):
        c=parity_adaptive_css64();rng=np.random.default_rng(20261);active=(0,3,7,9)
        x=rng.normal(size=(8,16));x/=np.linalg.norm(x,axis=1,keepdims=True)
        a=RealBatchedCSSSector(c,8,active,x);b=BatchedCSSSector(c,8,active,x)
        self.assertEqual(a.logical_state_bytes,b.logical_state_bytes//2)
        cx=np.eye(4)[[0,3,2,1]]
        for k in range(40):
            sites=tuple(map(int,rng.choice(active,2,replace=False)))
            angle=rng.normal(size=8)
            cos,sin=np.cos(angle/2),np.sin(angle/2);u=np.stack((np.stack((cos,-sin),axis=-1),np.stack((sin,cos),axis=-1)),axis=-2)
            a.ry(angle,sites[0]).cnot(*sites);b.logical(u,(sites[0],)).logical(cx,sites)
            np.testing.assert_allclose(a.state,b.state,atol=2e-15,rtol=0);self.assertTrue(a.preserves_real)
        # Exact complex phase requires and triggers storage expansion.
        phase=np.diag([1,1j])
        a.logical(phase,(3,));b.logical(phase,(3,))
        self.assertFalse(a.preserves_real);self.assertEqual(a.logical_state_bytes,b.logical_state_bytes)
        np.testing.assert_allclose(a.state,b.state,atol=3e-15,rtol=0)
        a.ry(.2,3).cnot(3,7);b.logical(np.array([[np.cos(.1),-np.sin(.1)],[np.sin(.1),np.cos(.1)]]),(3,)).logical(cx,(3,7))
        np.testing.assert_allclose(a.state,b.state,atol=3e-15,rtol=0)

    def test_real_logical_pauli_and_validation(self):
        c=parity_adaptive_css64();a=RealBatchedCSSSector(c,4,(0,1))
        a.ry(.5,0)
        x=np.array([c.lx[0],c.lx[11],c.lx[1],c.lx[10]],np.uint64)
        z=np.array([c.lz[0],c.lz[11],c.lz[1],c.lz[10]],np.uint64)
        a.pauli(x,z).canonicalize()
        self.assertTrue(a.preserves_real);np.testing.assert_array_equal(a.fixed,[0,1<<11,0,1<<10])
        with self.assertRaises(ValueError):a.ry(np.nan,0)
        with self.assertRaises(ValueError):a.cnot(0,0)
        with self.assertRaises(ValueError):a.ry(.2,11)

    def test_native_real_mixed_gate_and_frame(self):
        import platform
        if platform.system()!="Linux" or platform.machine()!="x86_64":self.skipTest("Linux x86_64 native artifact")
        from axiom_gtc.native_real_css_sector import NativeRealCSSSector
        from axiom_gtc.parity_ten_css64 import parity_ten_css64
        c=parity_ten_css64();rng=np.random.default_rng(4132)
        a=rng.normal(size=(4,16));a/=np.linalg.norm(a,axis=1,keepdims=True)
        q=NativeRealCSSSector(c,4,(0,1,3,7),a);ref=RealBatchedCSSSector(c,4,(0,1,3,7),a)
        try:
            for j in range(8):
                angle=rng.normal(size=4);q.ry(angle,1).cnot(1,7);ref.ry(angle,1).cnot(1,7)
                x=np.array([c.lx[k] for k in (0,1,11,7)],np.uint64);z=np.array([c.lz[k] for k in (1,0,11,7)],np.uint64)
                q.pauli(x,z).canonicalize();ref.pauli(x,z).canonicalize()
                np.testing.assert_array_equal(q.state,ref.state);np.testing.assert_array_equal(q.fixed,ref.fixed)
                self.assertTrue(q.preserves_real)
            phase=np.diag([1,1j]);q.logical(phase,(1,));ref.logical(phase,(1,));self.assertFalse(q.preserves_real)
            q.pauli(x,z).canonicalize();ref.pauli(x,z).canonicalize();np.testing.assert_array_equal(q.state,ref.state)
        finally:q.close()
