import platform,unittest
import numpy as np
from axiom_gtc.parity_adaptive_css64 import parity_adaptive_css64,ADAPTIVE_TARGET_MASK
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_physical_x7 import NativePhysicalX7

@unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux x86_64 native artifact")
class PhysicalX7Tests(unittest.TestCase):
    def test_radius_seven_search_and_abstention(self):
        c=parity_adaptive_css64();rng=np.random.default_rng(4130)
        with NativePhysicalX7(c,ADAPTIVE_TARGET_MASK) as d,NativeBCHX(c,spectator_x_mask=ADAPTIVE_TARGET_MASK,physical_min_weight=True) as ref:
            masks=[sum(1<<int(i) for i in rng.choice(64,w,replace=False)) for w in range(8) for _ in range(32)]
            syndromes=np.array([c.syndrome(x,0)[0] for x in masks],np.uint64)
            actual,valid=d.decode_x_batch(syndromes);self.assertTrue(valid.all())
            fallback=0
            for m,s,v in zip(masks,syndromes,actual):
                v=int(v);self.assertEqual(d.decode_x(int(s)),v)
                self.assertEqual(c.syndrome(v,0)[0],int(s));self.assertLessEqual(v.bit_count(),m.bit_count())
                old=ref.decode_x(int(s))
                if old is not None:self.assertEqual(v,old)
                else:
                    fallback+=1;self.assertEqual(v.bit_count(),7)
                    candidates=[]
                    for q in range(64):
                        r=ref.decode_x(int(s)^c.syndrome(1<<q,0)[0])
                        if r is not None:candidates.append(r^(1<<q))
                    self.assertEqual(v,min(candidates,key=lambda x:(x.bit_count(),x)))
            self.assertGreater(fallback,0)
            # Known <=5 vs6 ambiguity remains physically uncorrectable for both.
            e5,e6=554050854976,10953041266299895808
            v=d.decode_x(c.syndrome(e6,0)[0]);self.assertEqual(v.bit_count(),5)
            self.assertNotEqual(c.logical_masks(v^e6,0),(0,0))
            # Some high-weight syndromes must still abstain.
            high=[sum(1<<int(i) for i in rng.choice(64,14,replace=False)) for _ in range(32)]
            _,ok=d.decode_x_batch(np.array([c.syndrome(m,0)[0] for m in high],np.uint64));self.assertFalse(ok.all())

    def test_selected_ten_receipts(self):
        import hashlib,json
        from pathlib import Path
        from axiom_gtc.parity_ten_css64 import parity_ten_css64
        root=Path(__file__).resolve().parents[1]
        c=parity_ten_css64()
        for name in ("native-physical-x7-receipt.json","native-real-css-model-receipt.json"):
            r=json.loads((root/'benchmarks'/name).read_text())
            for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
            for k,vals in r['exact_masks'].items():self.assertEqual(tuple(map(int,vals)),getattr(c,k))
        x=json.loads((root/'benchmarks/native-physical-x7-receipt.json').read_text())
        self.assertEqual(x['z_failure_units'],330859)
        self.assertEqual(x['panels']['7']['admitted']['radius7'],512)
        self.assertGreater(x['panels']['7']['residual_logical_failures']['radius7'],0)
        self.assertTrue(x['exhaustive_le3']['correct_logical_classes'])
        r=json.loads((root/'benchmarks/native-real-css-model-receipt.json').read_text())
        self.assertEqual(hashlib.sha256((root/'benchmarks/qtoken-alice-receipt.json').read_bytes()).hexdigest(),r['checkpoint_sha256'])
        for p in r['panels'].values():
            self.assertEqual(p['argmax_matches'],32);self.assertLess(p['max_state_error'],2e-14)
            self.assertEqual(p['storage']['real_native']['logical_bytes']*2,p['storage']['complex_numpy']['logical_bytes'])

    def test_exact_upstream_ten_site_certificate(self):
        import hashlib,json
        from fractions import Fraction
        from pathlib import Path
        from axiom_gtc.parity_ten_css64 import parity_ten_css64
        p=Path(__file__).resolve().parents[1]/'benchmarks/data/qec64-parity-next910.json';r=json.loads(p.read_text());c=parity_ten_css64()
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'7dfef689cb31d3dc2c60c9c31b9aab033e27a98936bd1b5ffccfdd8b60571c44')
        for k in ('sx','sz','lx','lz'):self.assertEqual(tuple(map(int,r[k])),getattr(c,k))
        self.assertLess(Fraction(r['selected']['exact_upper']),Fraction(r['previous_exact_lower']))
        self.assertEqual(r['selected']['X_failure_count_upper_weights_2_through_7'],[0,0,0,0,37422,18542040])
