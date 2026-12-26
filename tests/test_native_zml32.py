import hashlib
import json
import math
from pathlib import Path
import platform
import random
import unittest
import numpy as np
from axiom_gtc.multi_css_sector import MultiCSSCode
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.parity_wide_css64 import WIDE_TARGET_MASK
from axiom_gtc.packed_z_ml import PackedZML
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_parity_ml import NativeParityMLDecoder
from axiom_gtc.factorized_css_sector import FactorizedCSSSector
from axiom_gtc.native_zml32 import NativePackedZML,NATIVE_LIBRARY,NATIVE_SHA256,_load,_array,MAX_BATCH

ROOT=Path(__file__).resolve().parents[1]
LINUX=platform.system()=='Linux' and platform.machine()=='x86_64'


@unittest.skipUnless(LINUX,'native Z ML artifact Linux x86_64')
class NativeZML32Tests(unittest.TestCase):
    def test_artifact_and_receipt(self):
        self.assertEqual(NATIVE_LIBRARY.read_bytes()[:4],b'\x7fELF');self.assertEqual(hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),NATIVE_SHA256);self.assertTrue(NATIVE_LIBRARY.stat().st_mode&0o111)
        manifest=json.loads((ROOT/'native/zml32/binary-manifest.json').read_text());self.assertEqual(manifest['binary_sha256'],NATIVE_SHA256);self.assertEqual(manifest['binary_size_bytes'],NATIVE_LIBRARY.stat().st_size)
        for p,d in manifest['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        r=json.loads((ROOT/'benchmarks/qec64-native-zml32-receipt.json').read_text())
        for p,d in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        self.assertEqual(r['exact_whole_table']['patterns'],sum(math.comb(64,w) for w in range(5)));self.assertEqual(r['exact_whole_table']['failure_units'],342387)
        self.assertTrue(r['independent_dictionary_oracle']['winner_masks_all_identical']);self.assertEqual(r['independent_dictionary_oracle']['failure_units'],342387)
        self.assertEqual(r['setup']['retained_table_reduction'],.5)

    def test_whole_table_and_batch_for_selected_and_generic_targets(self):
        rng=random.Random(606)
        for t,expected in [(5123,356752),(WIDE_TARGET_MASK,342387),(127,338820),(255,336500)]:
            c=parity_highrate_css64(t);p=PackedZML(c)
            with NativePackedZML(c) as n:
                self.assertIsInstance(n,PackedZML);np.testing.assert_array_equal(n.table_masks(),p._table)
                self.assertEqual((n.patterns,n.syndromes,n.logical_classes,n.failure_units),(p.patterns,p.syndromes,p.logical_classes,expected));self.assertEqual(n.retained_table_bytes,p.retained_table_bytes//2)
                syn=np.array([rng.randrange(1<<len(c.sx)) for _ in range(512)],np.uint64)
                m,v=n.representative_batch(syn);ref=[p.representative(int(s)) for s in syn];self.assertEqual([int(a) if b else None for a,b in zip(m,v)],ref);self.assertEqual([n.representative(int(s)) for s in syn],ref)
                self.assertEqual(n.total_units,sum(math.comb(64,w)*9999**(4-w) for w in range(5)))

    def test_deterministic_tie_and_degenerate_class_first(self):
        # X check X0X1, logical X0 and logical Z0Z1; all other Zs fixed.
        # Z0 and Z1 share syndrome and equal probability but logical labels 1 and 0.
        # Lowest logical character wins, even though its representative mask=2>1.
        c=MultiCSSCode(64,(3,),tuple(1<<q for q in range(2,64)),(1,),(3,));p=PackedZML(c)
        with NativePackedZML(c) as n:
            self.assertEqual(n.representative(1),2);self.assertEqual(n.representative(0),0);self.assertEqual(n.failure_units,p.failure_units);self.assertEqual(n.logical_classes,4)
            np.testing.assert_array_equal(n.table_masks(),p._table)
            self.assertEqual(c.syndrome(0,1),c.syndrome(0,2));self.assertEqual(c.logical_masks(0,2),(0,0));self.assertEqual(c.logical_masks(0,1),(0,1))

    def test_existing_combined_decoder_and_factorized_state(self):
        c=parity_highrate_css64(WIDE_TARGET_MASK);p=PackedZML(c);rng=np.random.default_rng(411)
        with NativePackedZML(c) as z,NativeBCHX(c,spectator_x_mask=WIDE_TARGET_MASK,hybrid_radius=2,physical_min_weight=True) as x:
            old=NativeParityMLDecoder(x,p);new=NativeParityMLDecoder(x,z)
            a=rng.normal(size=256)+1j*rng.normal(size=256);a/=np.linalg.norm(a)
            for i in range(32):
                xx=sum(1<<int(j) for j in rng.choice(64,i%6,replace=False));zz=sum(1<<int(j) for j in rng.choice(64,(i//2)%5,replace=False))
                f=FactorizedCSSSector(c,tuple(range(8)),a).pauli(xx,zz);g=FactorizedCSSSector(c,tuple(range(8)),a).pauli(xx,zz)
                self.assertEqual(new.representative(f.syndrome()),old.representative(g.syndrome()));self.assertEqual(f.correct(new),g.correct(old));np.testing.assert_array_equal(f.to_dense_sector().state,g.to_dense_sector().state)

    def test_domain_and_closed_and_native_raw_validation(self):
        c=parity_highrate_css64(WIDE_TARGET_MASK);d=NativePackedZML(c)
        for syn in (True,-1,1<<len(c.sx),float('nan')):
            with self.assertRaises(ValueError):d.representative(syn)
        for bad in (np.array([0],np.int64),np.array([[0]],np.uint64),np.array([1<<len(c.sx)],np.uint64),np.empty(MAX_BATCH+1,np.uint64)):
            with self.assertRaises(ValueError):d.representative_batch(bad)
        m,v=d.representative_batch(np.empty(0,np.uint64));self.assertEqual(m.shape,(0,));self.assertEqual(v.shape,(0,));d.close();d.close()
        for fn in (lambda:d.representative(0),lambda:d.representative_batch(np.array([0],np.uint64)),d.table_masks):
            with self.assertRaises(RuntimeError):fn()
        with self.assertRaises(ValueError):NativePackedZML(MultiCSSCode(2,(),(3,),(3,),(1,)))
        wide=MultiCSSCode(64,tuple(1<<q for q in range(21)),tuple(1<<q for q in range(22,64)),(1<<21,),(1<<21,))
        with self.assertRaises(ValueError):NativePackedZML(wide)
        lib=_load();self.assertFalse(lib.zml32_create(_array((3,)),1,_array((3,)),1));self.assertFalse(lib.zml32_create(_array((3,3)),2,_array((1,)),1))

if __name__=='__main__':unittest.main()
