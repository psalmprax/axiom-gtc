import hashlib,json,platform,unittest
from pathlib import Path
import numpy as np
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder
from axiom_gtc.packed_z_ml import PackedZML,ParityPhysicalMLDecoder
from axiom_gtc.factorized_css_sector import FactorizedCSSSector
from axiom_gtc.native_bchx import NativeBCHX,NATIVE_LIBRARY
from axiom_gtc.native_parity_ml import NativeParityMLDecoder

class NativeParityTests(unittest.TestCase):
    @unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux x86_64 native artifact")
    def test_exact_native_and_factorized_recovery(self):
        rng=np.random.default_rng(411)
        for mask in (5123,528411):
            code=parity_highrate_css64(mask);z=PackedZML(code)
            self.assertEqual(z.failure_units,356752 if mask==5123 else 342387)
            py=ParityPhysicalMLDecoder(BCHMultiCSSDecoder(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True),z)
            with NativeBCHX(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True) as nx:
                n=NativeParityMLDecoder(nx,z)
                a=rng.normal(size=256)+1j*rng.normal(size=256);a/=np.linalg.norm(a)
                for w in range(6):
                    for _ in range(8):
                        xx=sum(1<<int(i) for i in rng.choice(64,w,replace=False))
                        zz=sum(1<<int(i) for i in rng.choice(64,3,replace=False))
                        f=FactorizedCSSSector(code,tuple(range(8)),a)
                        dense=f.to_dense_sector()
                        f.pauli(xx,zz);dense.pauli(xx,zz)
                        self.assertEqual(py.representative(f.syndrome()),n.representative(f.syndrome()))
                        self.assertEqual(f.correct(n),py.correct(dense))
                        np.testing.assert_array_equal(f.to_dense_sector().state,dense.state)
                # A nontrivial logical witness remains undetectable, and its
                # fixed factor action must be preserved, not silently dropped.
                f=FactorizedCSSSector(code,tuple(range(8)),a).pauli(code.lx[11],0)
                self.assertEqual(f.syndrome(),(0,0));f.correct(n)
                self.assertEqual(f.fixed_word,1<<11);self.assertEqual(f.logical_state_bytes,4096)
                if mask==528411:
                    e5,e6=17051776,9529625762227814400
                    self.assertEqual((e5.bit_count(),e6.bit_count()),(5,6))
                    self.assertEqual(code.syndrome(e5,0),code.syndrome(e6,0))
                    self.assertEqual(code.logical_masks(e5^e6,0),(116,0))
                    rep=n.representative(code.syndrome(e6,0));self.assertEqual(rep[0].bit_count(),5)
                    self.assertNotEqual(code.logical_masks(e6^rep[0],0),(0,0))

    def test_native_receipts(self):
        root=Path(__file__).resolve().parents[1]
        for name,mask in (('native-factorized-css-model-receipt.json',5123),('native-factorized-css-wide-candidate.json',528411)):
            r=json.loads((root/'benchmarks'/name).read_text());self.assertEqual(int(r['target_mask']),mask)
            self.assertEqual(r['native_library_sha256'],hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest())
            self.assertEqual(r['packed_z_table_bytes'],4194304)
            for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
            c=parity_highrate_css64(mask)
            for k,vals in r['exact_masks'].items():self.assertEqual(tuple(map(int,vals)),getattr(c,k))
            for p in r['panels'].values():self.assertEqual(p['argmax_matches'],32);self.assertLess(p['max_state_error'],2e-14)

    def test_selected_wide_receipt(self):
        from axiom_gtc.parity_wide_css64 import parity_wide_css64,WIDE_TARGET_MASK
        root=Path(__file__).resolve().parents[1]
        r=json.loads((root/'benchmarks/native-wide-css-x-receipt.json').read_text())
        self.assertEqual(int(r['target_mask']),WIDE_TARGET_MASK)
        self.assertEqual(r['native_library_sha256'],hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest())
        self.assertEqual(r['exhaustive_le3']['patterns'],43745)
        self.assertTrue(r['exhaustive_le3']['correct_logical_classes'])
        for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
        c=parity_wide_css64()
        for k,vals in r['exact_masks'].items():self.assertEqual(tuple(map(int,vals)),getattr(c,k))

    def test_exact_cross_repository_candidate(self):
        from fractions import Fraction
        from axiom_gtc.parity_wide_css64 import parity_wide_css64
        root=Path(__file__).resolve().parents[1]
        p=root/'benchmarks/data/qec64-parity-wide.json'
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'657b7141cc62bdd7dd727a7f740bdc7471630ee8d7a933598bf98867a0c8dc93')
        r=json.loads(p.read_text());c=parity_wide_css64()
        for k in ('sx','sz','lx','lz'):self.assertEqual(tuple(map(int,r[k])),getattr(c,k))
        self.assertLess(Fraction(r['selected']['exact_upper']),Fraction(r['previous_exact_lower']))
        self.assertEqual(r['selected']['X_logical_weights_8_through_12'],[0,0,0,12,69])
        self.assertEqual(r['selected']['z_units'],342387)
