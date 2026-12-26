import unittest
import numpy as np
from axiom_gtc.direct_sum_css import DirectSumCSSCode,DirectSumCSSSector
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector
from axiom_gtc.css_code_sector import rank,parity
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.native_parity_ml import NativeParityMLDecoder

H=np.array([[1,1],[1,-1]])/np.sqrt(2)
CNOT=np.eye(4);CNOT[:,[1,3]]=CNOT[:,[3,1]]

class DirectSumTests(unittest.TestCase):
    def test_exact_composition(self):
        c=parity_twelve_css64();d=DirectSumCSSCode((c,c))
        self.assertEqual((d.n,d.k,len(d.sx),len(d.sz)),(128,24,38,66))
        self.assertEqual(rank(d.sx),38);self.assertEqual(rank(d.sz),66)
        self.assertTrue(all(not parity(x,z) for x in d.sx for z in (*d.sz,*d.lz)))
        self.assertTrue(all(parity(x,z)==(i==j) for i,x in enumerate(d.lx) for j,z in enumerate(d.lz)))
        self.assertEqual(d.basis_support,1<<38)
        with self.assertRaises(ValueError):d.mask(1<<128)
        self.assertEqual(d.split(d.join((5,7))),(5,7))

    def test_small_dense_complex(self):
        c=MultiCSSCode(3,(3,),(4,),(1,),(3,))
        d=DirectSumCSSCode((c,c));full=MultiCSSCode(d.n,d.sx,d.sz,d.lx,d.lz)
        p=DirectSumCSSSector(d,((0,),(1,)));q=MultiCSSSector(full)
        for u,sites in ((H,(0,)),(CNOT,(0,1)),(np.diag([1,1j]),(1,))):
            p.logical(u,sites);q.logical(u,sites)
        np.testing.assert_allclose(p.logical_state(),q.state,atol=1e-14)
        p.pauli(d.lx[0],d.lz[1]).pauli(d.lx[1],d.lz[0]);q.pauli(d.lx[0],d.lz[1]).pauli(d.lx[1],d.lz[0])
        for w in range(1<<d.n):self.assertAlmostEqual(p.amplitude(w),q.amplitude(w))
        p.canonicalize();q.canonicalize();np.testing.assert_allclose(p.logical_state(),q.state,atol=1e-14)

    def test_actual_native_and_atomic(self):
        c=parity_twelve_css64();d=DirectSumCSSCode((c,c));rng=np.random.default_rng(42)
        with NativeFusedPhysicalX7(c,TWELVE_TARGET_MASK) as x,NativePackedZML(c) as z:
            decoder=NativeParityMLDecoder(x,z)
            p=DirectSumCSSSector(d,((0,),(12,)));p.logical(H,(0,)).logical(CNOT,(0,12))
            before=(p.logical_amplitude(0),p.logical_amplitude(1|(1<<12)))
            for _ in range(32):
                a=[sum(1<<int(i) for i in rng.choice(64,3,replace=False)) for _ in range(2)]
                b=[sum(1<<int(i) for i in rng.choice(64,3,replace=False)) for _ in range(2)]
                p.pauli(d.join(a),d.join(b));self.assertIsNotNone(p.correct((decoder,decoder)))
            np.testing.assert_allclose(np.abs(before),np.abs((p.logical_amplitude(0),p.logical_amplitude(1|(1<<12)))),atol=1e-14)
            class Bad:
                code=c
                def representative(self,s):return (0,0)
            p.pauli(1<<64,0);syn=p.syndrome()
            with self.assertRaises(ValueError):p.correct((decoder,Bad()))
            self.assertEqual(p.syndrome(),syn)
            Bad.representative=lambda self,s:None
            self.assertIsNone(p.correct((decoder,Bad())));self.assertEqual(p.syndrome(),syn)
            self.assertIsNotNone(p.correct((decoder,decoder)))

    def test_capacity_budgets(self):
        c=parity_twelve_css64();d=DirectSumCSSCode((c,c))
        p=DirectSumCSSSector(d,(tuple(range(12)),tuple(range(12,24))))
        self.assertEqual(p.logical_state_bytes,131072)
        with self.assertRaises(ValueError):p.logical(CNOT,(0,12))
        self.assertEqual(p.logical_state_bytes,131072)
        p=DirectSumCSSSector(d,(tuple(range(8)),tuple(range(12,20))))
        p.logical(H,(0,)).logical(CNOT,(0,12));self.assertEqual(p.logical_state_bytes,1048576)
        self.assertAlmostEqual(abs(p.logical_amplitude(0))**2,.5)
        self.assertAlmostEqual(abs(p.logical_amplitude(1|(1<<12)))**2,.5)
        with self.assertRaises(ValueError):p.logical_state()
        with self.assertRaises(ValueError):p.logical(CNOT,(0,8))
