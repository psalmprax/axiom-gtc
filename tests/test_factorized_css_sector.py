import unittest
import numpy as np
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.factorized_css_sector import FactorizedCSSSector
from axiom_gtc.multi_css_sector import MultiCSSSector,MultiCSSDecoder

class FactorizedTests(unittest.TestCase):
    def test_exact_promotion_logical_errors_and_dense_reference(self):
        c=parity_highrate_css64();rng=np.random.default_rng(3344)
        a=rng.normal(size=16)+1j*rng.normal(size=16);a/=np.linalg.norm(a)
        q=FactorizedCSSSector(c,(0,3,7,9),a,fixed_word=(1<<2)|(1<<10));ref=q.to_dense_sector()
        self.assertEqual(q.logical_state_bytes,256)
        # Nontrivial logical frame on active and fixed coordinates. Preserve
        # exact global phase and inactive-bit flips, without dense promotion.
        for j in (2,7,11,0,10):
            x,z=c.lx[j],c.lz[j]
            q.pauli(x,z).canonicalize();ref.pauli(x,z).canonicalize()
            np.testing.assert_array_equal(q.to_dense_sector().state,ref.state)
        self.assertEqual(len(q.active),4)
        for sites in ((3,),(9,0),(2,),(10,11),(5,7),(8,1),(4,6)):
            raw=rng.normal(size=(1<<len(sites),)*2)+1j*rng.normal(size=(1<<len(sites),)*2)
            u,_=np.linalg.qr(raw)
            q.logical(u,sites);ref.logical(u,sites)
            np.testing.assert_allclose(q.to_dense_sector().state,ref.state,rtol=0,atol=2e-15)
        self.assertEqual(q.active,tuple(range(12)))
        self.assertEqual(q.logical_state_bytes,65536)

    def test_framed_amplitudes_and_recovery(self):
        c=parity_highrate_css64();rng=np.random.default_rng(3345)
        a=rng.normal(size=256)+1j*rng.normal(size=256);a/=np.linalg.norm(a)
        q=FactorizedCSSSector(c,tuple(range(8)),a);ref=q.to_dense_sector();d=MultiCSSDecoder(c,3,3)
        for w in range(1,4):
            for _ in range(20):
                x,z=(sum(1<<int(i) for i in rng.choice(64,w,replace=False)) for _ in range(2))
                q.pauli(x,z);ref.pauli(x,z)
                for _ in range(4):
                    branch=int(rng.integers(4096));coeff=int(rng.integers(1<<len(c.sx)))
                    word=q.x
                    for i,g in enumerate(c.lx):
                        if branch>>i&1:word^=g
                    for i,g in enumerate(c.sx):
                        if coeff>>i&1:word^=g
                    self.assertEqual(q.amplitude(word),ref.amplitude(word))
                self.assertEqual(q.correct(d),ref.correct(d))
                np.testing.assert_array_equal(q.to_dense_sector().state,ref.state)
        self.assertEqual(q.logical_state_bytes,4096)
        self.assertEqual(ref.state.nbytes,65536)
        q.pauli(1,0)
        if q.syndrome()!=(0,0):
            with self.assertRaises(ValueError):q.logical(np.eye(2),(11,))
            self.assertEqual(q.active,tuple(range(8)))

    def test_fixed_factor_validation(self):
        c=parity_highrate_css64()
        for active,word in (((2,1),0),((1,1),0),((1,),2),((12,),0)):
            with self.assertRaises(ValueError):FactorizedCSSSector(c,active,fixed_word=word)
        q=FactorizedCSSSector(c);self.assertEqual(q.logical_state_bytes,16)
        q.logical(np.array([[0,1],[1,0]]),(11,))
        self.assertEqual(q.active,(11,));self.assertEqual(q.to_dense_sector().state[1<<11],1.)

    def test_receipt_identity_and_storage(self):
        import hashlib,json
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        r=json.loads((root/'benchmarks/factorized-css-model-receipt.json').read_text())
        self.assertEqual(r['logical_state_bytes'],{'dense':65536,'factorized':4096})
        for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
        self.assertEqual(hashlib.sha256((root/'benchmarks/qtoken-alice-receipt.json').read_bytes()).hexdigest(),r['checkpoint_sha256'])
        for p in r['panels'].values():
            self.assertEqual(p['argmax_matches'],32);self.assertLess(p['max_state_error'],2e-14)
            self.assertEqual(len(p['seconds']['dense']),3);self.assertEqual(len(p['seconds']['factorized']),3)
