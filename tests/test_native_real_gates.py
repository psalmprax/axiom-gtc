import platform,unittest
import numpy as np
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64
from axiom_gtc.native_real_css_sector import NativeRealCSSSector
from axiom_gtc.native_real_gates import NativeRealGateCSSSector

@unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux x86_64 native artifacts")
class NativeRealGatesTests(unittest.TestCase):
    def test_inplace_real_exact_and_complex_promotion(self):
        code=parity_twelve_css64();rng=np.random.default_rng(515)
        a=rng.normal(size=(8,256));a/=np.linalg.norm(a,axis=1,keepdims=True)
        with NativeRealGateCSSSector(code,8,tuple(range(8)),a) as n,NativeRealCSSSector(code,8,tuple(range(8)),a) as r:
            for i in range(40):
                sites=tuple(map(int,rng.choice(8,2,replace=False)))
                theta=rng.normal(size=8)
                n.ry(theta,sites[0]).cnot(*sites);r.ry(theta,sites[0]).cnot(*sites)
                np.testing.assert_allclose(n.state,r.state,atol=2e-15,rtol=0)
            x=np.array([code.lx[i] for i in range(8)],np.uint64);z=np.array([code.lz[i+4] for i in range(8)],np.uint64)
            n.pauli(x,z).canonicalize();r.pauli(x,z).canonicalize()
            np.testing.assert_allclose(n.state,r.state,atol=2e-15,rtol=0);self.assertEqual(n.logical_state_bytes,8*2048)
            phase=np.diag([1,1j]);n.logical(phase,(0,));r.logical(phase,(0,))
            self.assertFalse(n.preserves_real);n.ry(.3,1).cnot(1,2);r.ry(.3,1).cnot(1,2)
            np.testing.assert_allclose(n.state,r.state,atol=2e-15,rtol=0)
            with self.assertRaises(ValueError):n.ry(1j,0)

    def test_selected_twelve_fused_and_z_exact(self):
        import itertools,json,hashlib
        from pathlib import Path
        from fractions import Fraction
        from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
        from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
        from axiom_gtc.native_physical_x7 import NativePhysicalX7
        from axiom_gtc.native_zml32 import NativePackedZML
        from axiom_gtc.packed_z_ml import PackedZML
        root=Path(__file__).resolve().parents[1]
        r=json.loads((root/'benchmarks/data/qec64-parity-next1112.json').read_text())
        self.assertEqual(hashlib.sha256((root/'benchmarks/data/qec64-parity-next1112.json').read_bytes()).hexdigest(),'15c23533f2541ddbae4ec8ab3dc222fb95e6d845a199490a81abec0e0841d395')
        c=parity_twelve_css64()
        for k in ('sx','sz','lx','lz'):self.assertEqual(tuple(map(int,r[k])),getattr(c,k))
        self.assertLess(Fraction(r['selected']['exact_upper']),Fraction(r['previous_exact_lower']))
        with NativePackedZML(c) as z,NativePhysicalX7(c,TWELVE_TARGET_MASK) as a,NativeFusedPhysicalX7(c,TWELVE_TARGET_MASK) as b:
            py=PackedZML(c);self.assertEqual(z.failure_units,329133);np.testing.assert_array_equal(z.table_masks(),py._table)
            masks=[sum(1<<q for q in pos) for w in range(4) for pos in itertools.combinations(range(64),w)]
            syn=np.array([c.syndrome(m,0)[0] for m in masks],np.uint64);x,v=a.decode_x_batch(syn);y,w=b.decode_x_batch(syn)
            np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(v,w);self.assertTrue(w.all())
            self.assertTrue(all(c.logical_masks(int(a)^m,0)==(0,0) for a,m in zip(y,masks)))
            e5,e6=545292576,12108068352853803008
            self.assertEqual(c.syndrome(e5,0),c.syndrome(e6,0))
            self.assertEqual(c.logical_masks(e5^e6,0),(202,0))
            self.assertEqual(b.decode_x(c.syndrome(e6,0)[0]).bit_count(),5)

    def test_model_receipt_identity(self):
        import json,hashlib
        from pathlib import Path
        r=Path(__file__).resolve().parents[1]
        rec=json.loads((r/'benchmarks/native-real-gate-model-receipt.json').read_text())
        for path,digest in rec['source_sha256'].items():self.assertEqual(hashlib.sha256((r/path).read_bytes()).hexdigest(),digest)
        self.assertEqual(hashlib.sha256((r/'benchmarks/qtoken-alice-receipt.json').read_bytes()).hexdigest(),rec['checkpoint_sha256'])
        self.assertEqual(rec['z_failure_units'],329133)
        for p in rec['panels'].values():self.assertEqual(p['argmax_matches'],32);self.assertLess(p['max_state_error'],2e-14)
        self.assertEqual(rec['matched_X7_queries']['7']['admitted'],512)
        self.assertGreater(rec['matched_X7_queries']['7']['residual_logical_failures'],0)
