import unittest,math
from itertools import combinations
from collections import Counter,defaultdict
import numpy as np
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.packed_z_ml import PackedZML

class PackedZMLTests(unittest.TestCase):
    def test_exact_full_quotient_aggregate(self):
        c=parity_highrate_css64(5123);d=PackedZML(c)
        self.assertEqual(d.patterns,sum(math.comb(64,w) for w in range(5)))
        self.assertEqual(d.failure_units,356752)
        self.assertEqual(d.retained_table_bytes,4194304)
        # Independent dictionary enumeration and decoder decisions. Use actual
        # mask logical signatures, and compute exact success mass for each syn.
        cols=[sum(((v>>q)&1)<<i for i,v in enumerate(c.sx+c.lx)) for q in range(64)]
        mask=(1<<len(c.sx))-1;mass=defaultdict(Counter)
        for w in range(5):
            unit=9999**(4-w)
            for pos in combinations(range(64),w):
                key=0
                for q in pos:key^=cols[q]
                mass[key&mask][key>>len(c.sx)]+=unit
        risk=0
        for syn,v in mass.items():
            r=d.representative(syn)
            self.assertIsNotNone(r)
            self.assertEqual(c.syndrome(0,r)[1],syn)
            char=c.logical_masks(0,r)[1]
            self.assertEqual(v[char],max(v.values()))
            risk+=sum(v.values())-v[char]
        self.assertEqual(risk,d.failure_units)
        for bad in (-1,1<<len(c.sx),True):
            with self.assertRaises(ValueError):d.representative(bad)

    def test_selected_physical_minweight_and_unavoidable_failure(self):
        from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder
        from axiom_gtc.packed_z_ml import ParityPhysicalMLDecoder
        from axiom_gtc.multi_css_sector import MultiCSSSector
        c=parity_highrate_css64(5123);x=BCHMultiCSSDecoder(c,spectator_x_mask=5123,physical_min_weight=True,hybrid_radius=2)
        d=ParityPhysicalMLDecoder(x,PackedZML(c))
        rng=np.random.default_rng(20261226)
        a=rng.normal(size=4096)+1j*rng.normal(size=4096);a/=np.linalg.norm(a)
        for w in range(6):
            for _ in range(30):
                xx=sum(1<<int(i) for i in rng.choice(64,w,replace=False))
                zz=sum(1<<int(i) for i in rng.choice(64,3,replace=False))
                q=MultiCSSSector(c,a).pauli(xx,zz)
                syn=q.syndrome();rep=d.representative(syn)
                self.assertIsNotNone(rep);self.assertLessEqual(rep[0].bit_count(),xx.bit_count())
                self.assertEqual(c.logical_masks(xx^rep[0],zz^rep[1]),(0,0))
                self.assertEqual(d.correct(q),syn)
                sign=(-1)**((xx&rep[1]).bit_count())
                np.testing.assert_array_equal(q.state,a*sign)
        e5,e6=20401356804,9944247181835763712
        self.assertEqual((e5.bit_count(),e6.bit_count()),(5,6))
        self.assertEqual(c.syndrome(e5,0),c.syndrome(e6,0))
        self.assertEqual(c.logical_masks(e5^e6,0),(178,0))
        choice=d.representative(c.syndrome(e6,0))
        self.assertEqual(choice[0].bit_count(),5)
        self.assertNotEqual(c.logical_masks(choice[0]^e6,0),(0,0))

    def test_pinned_model_receipts(self):
        import hashlib,json
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        c=parity_highrate_css64(5123)
        for name in ('parity-physical-ml-model-replay.json','parity-bch-model-replay.json'):
            r=json.loads((root/'benchmarks'/name).read_text())
            self.assertEqual(int(r['target_mask']),5123)
            for k,vals in r['exact_masks'].items():self.assertEqual(tuple(map(int,vals)),getattr(c,k))
            for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
            self.assertEqual(hashlib.sha256((root/'benchmarks/qtoken-alice-receipt.json').read_bytes()).hexdigest(),r['checkpoint_sha256'])
            self.assertEqual(sum(p['ideal_recovery_rounds'] for p in r['panels'].values()),3648)
            for p in r['panels'].values():self.assertEqual(p['argmax_matches'],32);self.assertLess(p['max_probability_error'],2e-14)
