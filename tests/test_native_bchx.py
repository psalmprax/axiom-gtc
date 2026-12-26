import hashlib
import json
from pathlib import Path
import platform
import random
import unittest
import numpy as np
from axiom_gtc.bch_css_decoder import BCHAxis,BCHMultiCSSDecoder
from axiom_gtc.highrate_css64 import highrate_css64
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.native_bchx import NativeBCHX,NATIVE_LIBRARY,NATIVE_SHA256,_load,_array,MAX_BATCH

ROOT=Path(__file__).resolve().parents[1]
LINUX=platform.system()=='Linux' and platform.machine()=='x86_64'


def direct(mask,rows):return sum(((mask&r).bit_count()%2)<<j for j,r in enumerate(rows))


@unittest.skipUnless(LINUX,'native BCH X artifact Linux x86_64')
class NativeBCHXTests(unittest.TestCase):
    def test_artifact_and_receipt(self):
        self.assertEqual(NATIVE_LIBRARY.read_bytes()[:4],b'\x7fELF');self.assertEqual(hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),NATIVE_SHA256);self.assertTrue(NATIVE_LIBRARY.stat().st_mode&0o111)
        manifest=json.loads((ROOT/'native/bchx/binary-manifest.json').read_text());self.assertEqual(manifest['binary_sha256'],NATIVE_SHA256);self.assertEqual(manifest['binary_size_bytes'],NATIVE_LIBRARY.stat().st_size)
        for p,d in manifest['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        r=json.loads((ROOT/'benchmarks/qec64-native-bchx-receipt.json').read_text())
        for p,d in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        self.assertEqual(r['exhaustive_weight_le3']['physical_masks'],43745);self.assertTrue(r['exhaustive_weight_le3']['all_exact_logical_classes']);self.assertEqual(r['logical_ambiguity']['residual_logical_X_masks'],[0,178])

    def test_scalar_batch_and_fixed_or_generic_graph(self):
        rng=random.Random(606)
        for t in (None,1,3,7,5123,63):
            c=highrate_css64() if t is None else parity_highrate_css64(t)
            for mode in ([False,True] if t is not None else [False]):
                for h in (0,1,2):
                    p=BCHMultiCSSDecoder(c,spectator_x_mask=t,hybrid_radius=h,physical_min_weight=mode)
                    with NativeBCHX(c,spectator_x_mask=t,hybrid_radius=h,physical_min_weight=mode) as n:
                        syn=[direct(sum(1<<j for j in rng.sample(range(64),i%12)),c.sz) for i in range(72)]
                        ref=[p.decode_x(s) for s in syn];self.assertEqual([n.decode_x(s) for s in syn],ref)
                        m,v=n.decode_x_batch(np.array(syn,np.uint64));self.assertEqual([int(a) if b else None for a,b in zip(m,v)],ref)
                        self.assertGreater(n.context_bytes,0);self.assertEqual(n.cache_entries,0 if not h else ((64 if h==1 else 2017)*(2 if t is None else 1)))

    def test_ambiguity_and_unsupported_fail_closed(self):
        c=parity_highrate_css64();d=NativeBCHX(c,spectator_x_mask=5123,physical_min_weight=True);a,b=20401356804,9944247181835763712;s=direct(a,c.sz)
        self.assertEqual(direct(b,c.sz),s);self.assertEqual(d.decode_x(s),a);self.assertEqual(c.logical_masks(a^b,0)[0],178)
        for bad in (True,-1,1<<len(c.sz),float('nan')):
            with self.assertRaises(ValueError):d.decode_x(bad)
        for bad in (np.array([0],np.int64),np.array([[0]],np.uint64),np.array([1<<len(c.sz)],np.uint64),np.empty(MAX_BATCH+1,np.uint64)):
            with self.assertRaises(ValueError):d.decode_x_batch(bad)
        empty=np.empty(0,np.uint64);m,v=d.decode_x_batch(empty);self.assertEqual(m.shape,(0,));self.assertEqual(v.shape,(0,))
        d.close();d.close();
        with self.assertRaises(RuntimeError):d.decode_x(0)
        with self.assertRaises(ValueError):NativeBCHX(c,root_start=63)
        with self.assertRaises(ValueError):NativeBCHX(c,spectator_x_mask=3,physical_min_weight=True)
        with self.assertRaises(ValueError):NativeBCHX(highrate_css64(),physical_min_weight=True)

    def test_native_independent_certificate_rejects_mutation(self):
        c=parity_highrate_css64();axis=BCHAxis(c.sz,1,6,'effective_x',5123);maps=tuple(v for row in axis.map_masks for v in row);lib=_load()
        good=lib.bchx_create(_array(c.sz),len(c.sz),_array(maps),len(maps),1,6,2,5123,axis._spectator_mask,_array(c.sx),len(c.sx),1);self.assertTrue(good);lib.bchx_free(good)
        bad=(maps[0]^1,)+maps[1:];self.assertFalse(lib.bchx_create(_array(c.sz),len(c.sz),_array(bad),len(bad),1,6,2,5123,axis._spectator_mask,_array(c.sx),len(c.sx),1))
        self.assertFalse(lib.bchx_create(_array(c.sz),len(c.sz),_array(maps),len(maps),1,6,2,3,axis._spectator_mask,_array(c.sx),len(c.sx),1))
        self.assertFalse(lib.bchx_create(_array(c.sz),len(c.sz),_array(maps),len(maps),1,6,2,5123,axis._spectator_mask,_array(c.sx[:-1]),len(c.sx)-1,1))

if __name__=='__main__':unittest.main()
