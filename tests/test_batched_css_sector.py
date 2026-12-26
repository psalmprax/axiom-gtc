import platform,unittest
import numpy as np
from axiom_gtc.parity_wide_css64 import parity_wide_css64
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.factorized_css_sector import FactorizedCSSSector
from axiom_gtc.batched_css_sector import BatchedCSSSector,NativeBatchParityDecoder
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.packed_z_ml import PackedZML

class BatchedSectorTests(unittest.TestCase):
    def test_exact_batch_gates_and_logical_frames(self):
        c=parity_wide_css64();rng=np.random.default_rng(413)
        a=rng.normal(size=(5,16))+1j*rng.normal(size=(5,16));a/=np.linalg.norm(a,axis=1,keepdims=True)
        fixed=np.array([0,2,4,6,2048],np.uint64)
        active=(0,3,7,9);b=BatchedCSSSector(c,5,active,a,fixed=fixed)
        ref=[FactorizedCSSSector(c,active,st,fixed_word=int(f)) for st,f in zip(a,fixed)]
        for sites in ((3,),(9,0),(7,3),(0,9)):
            dim=1<<len(sites);u=np.stack([np.linalg.qr(rng.normal(size=(dim,dim))+1j*rng.normal(size=(dim,dim)))[0] for _ in ref])
            b.logical(u,sites)
            for q,v in zip(ref,u):q.logical(v,sites)
            np.testing.assert_allclose(b.state,np.stack([q.state for q in ref]),atol=2e-15,rtol=0)
        x=np.array([c.lx[j] for j in (0,1,3,7,11)],np.uint64);z=np.array([c.lz[j] for j in (0,2,3,1,11)],np.uint64)
        b.pauli(x,z).canonicalize()
        for q,a1,a2 in zip(ref,x,z):q.pauli(int(a1),int(a2)).canonicalize()
        np.testing.assert_allclose(b.state,np.stack([q.state for q in ref]),atol=2e-15,rtol=0)
        np.testing.assert_array_equal(b.fixed,[q.fixed_word for q in ref])
        with self.assertRaises(ValueError):b.logical(np.eye(2),(11,))

    @unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux x86_64 native artifact")
    def test_native_batch_recovery_and_abstention(self):
        c=parity_highrate_css64(528411);rng=np.random.default_rng(414)
        xdec=NativeBCHX(c,spectator_x_mask=528411,physical_min_weight=True);d=NativeBatchParityDecoder(xdec,PackedZML(c))
        a=rng.normal(size=(12,256))+1j*rng.normal(size=(12,256));a/=np.linalg.norm(a,axis=1,keepdims=True)
        q=BatchedCSSSector(c,12,tuple(range(8)),a)
        for w in range(1,6):
            x=np.array([sum(1<<int(i) for i in rng.choice(64,w,replace=False)) for _ in range(12)],np.uint64)
            z=np.array([sum(1<<int(i) for i in rng.choice(64,3,replace=False)) for _ in range(12)],np.uint64)
            q.pauli(x,z);s=q.syndrome()
            expected=np.array([c.syndrome(int(a),int(b)) for a,b in zip(x,z)],np.uint64)
            np.testing.assert_array_equal(s[0],expected[:,0]);np.testing.assert_array_equal(s[1],expected[:,1])
            r=d.representative_batch(*s);self.assertTrue(r[2].all())
            self.assertIsNotNone(q.correct(d))
            np.testing.assert_allclose(abs(np.sum(a.conj()*q.state,axis=1)),np.ones(12),atol=2e-15)
        # One deliberately invalid syndrome: no partial batch mutation.
        for _ in range(32):
            x=np.array([sum(1<<int(i) for i in rng.choice(64,12,replace=False)) for _ in range(12)],np.uint64)
            if not d.representative_batch(*q._syndrome(x,np.zeros(12,np.uint64)))[2].all():break
        else:self.fail("expected an out-of-radius abstention")
        q.pauli(x,np.zeros(12,np.uint64));before=q.state.copy();self.assertIsNone(q.correct(d))
        np.testing.assert_array_equal(q.state,before);np.testing.assert_array_equal(q.x,x)
        xdec.close()

    @unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux x86_64 native artifacts")
    def test_selected_two_native_decoders_and_logical_ambiguity(self):
        from axiom_gtc.parity_adaptive_css64 import parity_adaptive_css64,ADAPTIVE_TARGET_MASK
        from axiom_gtc.native_zml32 import NativePackedZML
        from axiom_gtc.native_parity_ml import NativeParityMLDecoder
        c=parity_adaptive_css64();rng=np.random.default_rng(415)
        pyz=PackedZML(c)
        with NativePackedZML(c) as z,NativeBCHX(c,spectator_x_mask=ADAPTIVE_TARGET_MASK,physical_min_weight=True) as x:
            self.assertEqual(z.failure_units,334540)
            np.testing.assert_array_equal(z.table_masks(),pyz._table)
            d=NativeBatchParityDecoder(x,z);s=NativeParityMLDecoder(x,z)
            a=rng.normal(size=(8,256))+1j*rng.normal(size=(8,256));a/=np.linalg.norm(a,axis=1,keepdims=True)
            q=BatchedCSSSector(c,8,tuple(range(8)),a)
            ref=[FactorizedCSSSector(c,tuple(range(8)),row) for row in a]
            for w in range(6):
                xx=np.array([sum(1<<int(i) for i in rng.choice(64,w,replace=False)) for _ in range(8)],np.uint64)
                zz=np.array([sum(1<<int(i) for i in rng.choice(64,3,replace=False)) for _ in range(8)],np.uint64)
                q.pauli(xx,zz);self.assertIsNotNone(q.correct(d))
                for f,ex,ez in zip(ref,xx,zz):
                    f.pauli(int(ex),int(ez));self.assertIsNotNone(f.correct(s))
                np.testing.assert_array_equal(q.state,np.stack([f.state for f in ref]))
                np.testing.assert_array_equal(q.fixed,[f.fixed_word for f in ref])
            e5,e6=554050854976,10953041266299895808
            self.assertEqual((e5.bit_count(),e6.bit_count()),(5,6))
            self.assertEqual(c.syndrome(e5,0),c.syndrome(e6,0))
            self.assertEqual(c.logical_masks(e5^e6,0),(291,0))
            rep=x.decode_x(c.syndrome(e6,0)[0]);self.assertEqual(rep.bit_count(),5)
            self.assertNotEqual(c.logical_masks(rep^e6,0),(0,0))

    def test_retained_batch_model_receipts(self):
        import json,hashlib
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        for name,mask,units in (("batched-native-css-model-receipt.json",528411,342387),("batched-native-css-extended-candidate.json",137441055771,334540)):
            r=json.loads((root/'benchmarks'/name).read_text());self.assertEqual(int(r['mask']),mask);self.assertEqual(r['z_failure_units'],units)
            c=parity_highrate_css64(mask)
            for k,vals in r['exact_masks'].items():self.assertEqual(tuple(map(int,vals)),getattr(c,k))
            for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
            self.assertEqual(hashlib.sha256((root/'benchmarks/qtoken-alice-receipt.json').read_bytes()).hexdigest(),r['checkpoint_sha256'])
            self.assertEqual((r['python_z_table_bytes'],r['native_z_table_bytes']),(4194304,2097152))
            for panel in r['panels'].values():self.assertEqual(panel['argmax_matches'],32);self.assertLess(panel['max_state_error'],2e-14)

    def test_exact_upstream_selected_candidate(self):
        import json,hashlib
        from fractions import Fraction
        from pathlib import Path
        from axiom_gtc.parity_adaptive_css64 import parity_adaptive_css64
        p=Path(__file__).resolve().parents[1]/'benchmarks/data/qec64-parity-next.json'
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'65f8909d137e18f525466bb109cb188823531cab1f7c594638ac5d4e77c539ad')
        r=json.loads(p.read_text());c=parity_adaptive_css64()
        for k in ('sx','sz','lx','lz'):self.assertEqual(tuple(map(int,r[k])),getattr(c,k))
        self.assertEqual(r['selected']['z_units'],334540)
        self.assertLess(Fraction(r['selected']['exact_upper']),Fraction(r['previous_exact_lower']))
