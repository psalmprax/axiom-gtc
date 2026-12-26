import unittest
import numpy as np
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector
from axiom_gtc.multi_css_observables import MultiCSSBatch
from axiom_gtc.highrate_css64 import highrate_css64

class MultiObservablesTests(unittest.TestCase):
    def test_exhaustive_dense_amplitude_and_pauli(self):
        c=MultiCSSCode(4,(3,),(3,),(4,8),(4,8))
        rng=np.random.default_rng(2027);a=rng.normal(size=4)+1j*rng.normal(size=4);a/=np.linalg.norm(a)
        q=MultiCSSSector(c,a).pauli(6,9).pauli(3,5);b=MultiCSSBatch(c)
        dense=np.array([q.amplitude(i) for i in range(16)])
        np.testing.assert_array_equal(b.amplitudes(q,np.arange(16)),dense)
        for x in range(16):
            for z in range(16):
                p=np.zeros_like(dense)
                for i,v in enumerate(dense):
                    p[i^x]=1j**((x&z).bit_count()%4)*(-1)**((i&z).bit_count())*v
                self.assertAlmostEqual(b.pauli_expectation(q,x,z),np.vdot(dense,p),places=12)
        # Exact deterministic inverse coefficient map for every branch.
        got=b.from_coefficients(q,np.repeat(np.arange(4),2),np.tile(np.arange(2),4))
        expected=[(j*4)^g^q.x for j in range(4) for g in (0,3)]
        np.testing.assert_array_equal(got,expected)

    def test_highrate_sampling_and_queries(self):
        c=highrate_css64();b=MultiCSSBatch(c);rng=np.random.default_rng(2028)
        a=rng.normal(size=4096)+1j*rng.normal(size=4096);a/=np.linalg.norm(a)
        q=MultiCSSSector(c,a).pauli(1<<63,7)
        p=abs(a)**2;p/=p.sum()
        ref_rng=np.random.default_rng(2029)
        branches=ref_rng.choice(len(a),size=2000,p=p)
        coeffs=ref_rng.integers(0,1<<len(c.sx),size=2000,dtype=np.uint64)
        ref=[]
        for j,h in zip(branches,coeffs):
            word=q.x
            for i,v in enumerate(c.lx):
                if int(j)>>i&1:word^=v
            for i,v in enumerate(c.sx):
                if int(h)>>i&1:word^=v
            ref.append(word)
        np.testing.assert_array_equal(b.sample_z(q,2000,np.random.default_rng(2029)),np.array(ref,np.uint64))
        words=np.array(ref+[int(i) for i in rng.integers(0,1<<64,2000,dtype=np.uint64)],np.uint64)
        np.testing.assert_array_equal(b.amplitudes(q,words),np.array([q.amplitude(int(i)) for i in words]))
        # Pauli logical control and off-code zero.
        self.assertAlmostEqual(b.pauli_expectation(q,c.lx[0],0),(-1)**((c.lx[0]&q.z).bit_count())*np.vdot(a[np.arange(4096)^1],a),places=12)
        self.assertEqual(b.pauli_expectation(q,1<<63,0),0j)
        for bad in ([-1],[1.0],[],np.zeros((2,2),dtype=int)):
            with self.assertRaises(ValueError):b.amplitudes(q,bad)
        with self.assertRaises(ValueError):b.sample_z(q,1_000_001,rng)

    def test_zero_rank_and_64bit_index(self):
        c=MultiCSSCode(64,(),tuple(1<<i for i in range(63)),(1<<63,),(1<<63,))
        q=MultiCSSSector(c,(.6,.8j));b=MultiCSSBatch(c)
        np.testing.assert_array_equal(b.amplitudes(q,np.array([0,1<<63],np.uint64)),[.6,.8j])
        np.testing.assert_array_equal(b.from_coefficients(q,[0,1],[0,0]),np.array([0,1<<63],np.uint64))
        with self.assertRaises(ValueError):b.from_coefficients(q,[1],[1])

    def test_selected_parity_code_and_receipt(self):
        import json,hashlib
        from pathlib import Path
        from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
        c=parity_highrate_css64(5123)
        self.assertEqual((c.k,len(c.sx),len(c.sz)),(12,19,33))
        b=MultiCSSBatch(c);rng=np.random.default_rng(815)
        a=rng.normal(size=4096)+1j*rng.normal(size=4096);a/=np.linalg.norm(a)
        q=MultiCSSSector(c,a).pauli(5,1<<63)
        samples=b.sample_z(q,4096,rng);self.assertEqual(q.support,1<<31)
        np.testing.assert_array_equal(b.amplitudes(q,samples),np.array([q.amplitude(int(i)) for i in samples]))
        with self.assertRaises(ValueError):q.materialize()
        # Extra X stabilizer expectation is -1 under the injected spectator Z.
        self.assertAlmostEqual(b.pauli_expectation(q,c.sx[-1],0),-1)
        root=Path(__file__).resolve().parents[1]
        r=json.loads((root/'benchmarks/multi-css-observables-receipt.json').read_text())
        for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
        for k,vals in r['panels']['candidate']['exact_masks'].items():self.assertEqual(tuple(map(int,vals)),getattr(c,k))
        for p in r['panels'].values():
            self.assertEqual(p['logical_state_bytes'],65536)
            self.assertEqual(len(p['trials']),3)
            for t in p['trials']:self.assertEqual(t['amplitude_error'],0.);self.assertEqual(t['samples'],100000)
