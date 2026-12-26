import hashlib
from fractions import Fraction
import json
from pathlib import Path
import unittest
import numpy as np
from axiom_gtc.parity_k16_css64 import parity_k16_css64,TARGET_MASK,MASK_RECEIPT_SHA256
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64
from axiom_gtc.multi_css_sector import MultiCSSSector,MultiCSSDecoder
from axiom_gtc.native_css_frame import NativeFrameCSSSector
from axiom_gtc.css_code_sector import rank,parity

ROOT=Path(__file__).resolve().parents[1]

class FixedDataK16Tests(unittest.TestCase):
    def test_exact_masks_and_geometry(self):
        p=ROOT/'benchmarks/data/qec64-k16-selected-masks.json';r=json.loads(p.read_bytes())
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),MASK_RECEIPT_SHA256)
        self.assertEqual(int(r['mask']),TARGET_MASK)
        c=parity_k16_css64()
        for key in ('sx','sz','lx','lz'):self.assertEqual(tuple(map(int,r[key])),getattr(c,key))
        self.assertEqual((c.n,c.k,rank(c.sx),rank(c.sz)),(64,16,20,28))
        self.assertEqual(parity_twelve_css64().k,12)
        self.assertTrue(all(not parity(x,z) for x in c.sx for z in (*c.sz,*c.lz)))
        self.assertTrue(all(not parity(x,z) for x in c.lx for z in c.sz))
        self.assertTrue(all(parity(x,z)==(i==j) for i,x in enumerate(c.lx) for j,z in enumerate(c.lz)))

    def test_actual_logical_and_generic_recovery(self):
        c=parity_k16_css64();d=MultiCSSDecoder(c,3,3);rng=np.random.default_rng(16)
        v=rng.normal(size=65536)+1j*rng.normal(size=65536);v/=np.linalg.norm(v)
        q=MultiCSSSector(c,v)
        with NativeFrameCSSSector(c,1,tuple(range(16)),v[None,:]) as n:
            for i in range(16):
                u=np.diag([1,np.exp(1j*i)])
                q.logical(u,(i,));n.logical(u,(i,))
                x,z=(sum(1<<int(j) for j in rng.choice(64,3,replace=False)) for _ in range(2))
                syn=c.syndrome(x,z);rep=d.representative(syn);self.assertIsNotNone(rep)
                self.assertEqual(c.logical_masks(x^rep[0],z^rep[1]),(0,0))
                q.pauli(x,z);self.assertIsNotNone(q.correct(d))
                n.pauli(np.array([x],np.uint64),np.array([z],np.uint64))
                n.pauli(np.array([rep[0]],np.uint64),np.array([rep[1]],np.uint64)).canonicalize()
            np.testing.assert_array_equal(q.state,n.state[0])
        self.assertEqual(q.support,1<<36)
        with self.assertRaises(ValueError):q.materialize()
        before=q.state.copy();q.pauli(c.lx[-1],0)
        self.assertEqual(q.syndrome(),(0,0));q.canonicalize()
        np.testing.assert_array_equal(q.state,before[np.arange(65536)^32768])

    def test_output_receipt(self):
        r=json.loads((ROOT/'benchmarks/fixed-data-k16-receipt.json').read_text())
        for p,h in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),h)
        self.assertEqual(r['mask_receipt_sha256'],MASK_RECEIPT_SHA256)
        for key in ('k16','t12'):
            self.assertEqual(r[key]['radius3_axis_exhaustive_checks'],87490)
            self.assertEqual(r[key]['max_state_error_vs_independent_frame'],0.)
            self.assertTrue(r[key]['materialization_refused'])
            self.assertEqual(r[key]['max_amplitude_error'],0.)

    def test_upstream_study_identity(self):
        p=ROOT/'benchmarks/data/qec64-k16-study.json'
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'6a3c6f6befa3f0e3d83c9fc99b0f69a2bf1437e277c9097cf9c6726ad6533cbe')
        r=json.loads(p.read_bytes());selected=r['selected'];c=parity_k16_css64()
        for key in ('sx','sz','lx','lz'):self.assertEqual(tuple(map(int,selected[key])),getattr(c,key))
        self.assertEqual(int(selected['attachment_mask']),TARGET_MASK)
        # Compare independently reported certificates using exact arithmetic.
        # This does NOT infer a failure rate from the generic radius3 replay.
        self.assertGreater(Fraction(selected['exact_lower']),Fraction(r['frozen_T12_exact_upper']))
