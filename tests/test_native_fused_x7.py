import unittest
import json
import hashlib
from pathlib import Path
import numpy as np
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_physical_x7 import NativePhysicalX7
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7,NATIVE_LIBRARY

MASK=8865237303809

class FusedX7Tests(unittest.TestCase):
    def test_generic_exact(self):
        rng=np.random.default_rng(98)
        for mask in (3,137441055771,MASK):
            code=parity_highrate_css64(mask)
            with NativePhysicalX7(code,mask) as ref,NativeFusedPhysicalX7(code,mask) as fused:
                for w in (0,1,3,5,6,7,8,12):
                    originals=[sum(1<<int(i) for i in rng.choice(64,w,replace=False)) for _ in range(96)]
                    syn=np.array([code.syndrome(m,0)[0] for m in originals],np.uint64)
                    a,v=ref.decode_x_batch(syn);b,z=fused.decode_x_batch(syn)
                    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(v,z)
                    for m,s,x,ok in zip(originals,syn,b,z):
                        if ok:
                            self.assertEqual(code.syndrome(int(x),0)[0],int(s));self.assertLessEqual(int(x).bit_count(),min(w,7))
                        else:self.assertEqual(x,0)
                    for s in syn[:4]:self.assertEqual(ref.decode_x(int(s)),fused.decode_x(int(s)))

    def test_ambiguity_and_spectator(self):
        code=parity_highrate_css64(MASK)
        with NativePhysicalX7(code,MASK) as ref,NativeFusedPhysicalX7(code,MASK) as fused:
            a,b=1226834432,9304757887542755328
            syn=code.syndrome(a,0)[0];self.assertEqual(syn,code.syndrome(b,0)[0])
            self.assertNotEqual(code.logical_masks(a^b,0),(0,0));self.assertEqual(fused.decode_x(syn),a)
            rng=np.random.default_rng(11);seen=0
            for _ in range(96):
                m=(1<<63)|sum(1<<int(i) for i in rng.choice(63,6,replace=False));s=code.syndrome(m,0)[0]
                r=fused.decode_x(s);self.assertEqual(r,ref.decode_x(s));self.assertIsNotNone(r)
                seen+=r.bit_count()==7
            self.assertGreater(seen,0)

    def test_domain_and_budget(self):
        code=parity_highrate_css64(MASK)
        with NativeFusedPhysicalX7(code,MASK) as fused,NativeBCHX(code,spectator_x_mask=MASK,hybrid_radius=2,physical_min_weight=True) as six:
            rng=np.random.default_rng(19)
            while True:
                s=int(rng.integers(0,1<<len(code.sz)))
                if six.decode_x(s) is None and fused.decode_x(s) is None:break
            for value in (True,-1,1<<len(code.sz)):
                with self.assertRaises(ValueError):fused.decode_x(value)
            for value in (np.ones(2,np.int64),np.ones((2,2),np.uint64),np.array([1<<len(code.sz)],np.uint64)):
                with self.assertRaises(ValueError):fused.decode_x_batch(value)
            with self.assertRaisesRegex(ValueError,'fallback budget'):
                fused.decode_x_batch(np.full(16385,s,np.uint64))
            np.testing.assert_array_equal(fused.decode_x_batch(np.zeros(16385,np.uint64))[1],True)
            self.assertEqual(fused.decode_x_batch(np.empty(0,np.uint64))[0].size,0)
        with self.assertRaises(RuntimeError):fused.decode_x(0)
        with self.assertRaises(ValueError):NativeFusedPhysicalX7(code,MASK^1)

    def test_receipt_identity(self):
        root=Path(__file__).resolve().parents[1]
        r=json.loads((root/'benchmarks/native-fused-x7-receipt.json').read_text())
        self.assertEqual(hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),r['binary_sha256'])
        for p,h in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/p).read_bytes()).hexdigest(),h)
        self.assertEqual(r['results']['exhaustive_weight_le3']['rows'],43745)
        for p in r['results']['panels'].values():self.assertTrue(p['exact_masks_and_validity_match'])
