import hashlib
import json
from pathlib import Path
import random
import unittest
import numpy as np
from axiom_gtc.bch_css_decoder import BCHAxis,BCHMultiCSSDecoder
from axiom_gtc.highrate_css64 import highrate_css64
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSDecoder,MultiCSSSector

ROOT=Path(__file__).resolve().parents[1];S=1<<63


def mul(a,b):
    product=0
    for j in range(6):
        if b>>j&1:product^=a<<j
    for j in range(10,5,-1):
        if product>>j&1:product^=0x43<<(j-6)
    return product


def pow2(k):
    out=1
    for _ in range(k%63):out=mul(out,2)
    return out


def field(mask,e):
    result=0
    for q in range(63):
        if mask>>q&1:result^=pow2(e*q)
    return result


def direct(mask,rows):return sum(((mask&r).bit_count()%2)<<j for j,r in enumerate(rows))


def independent_rows(start,length):
    rows=[];basis={}
    for i in range(length):
        for bit in range(6):
            v=sum(((pow2((start+i)*q)>>bit)&1)<<q for q in range(63));r=v
            while r:
                h=r.bit_length()-1
                if h in basis:r^=basis[h]
                else:basis[h]=r;rows.append(v);break
    return tuple(rows)


def actual_graph():
    r=json.loads((ROOT/'benchmarks/data/qec64-parity-two-interim.json').read_text());return MultiCSSCode(64,*(tuple(map(int,r[k])) for k in ('sx','sz','lx','lz')))


class BCHDecoderTests(unittest.TestCase):
    def test_independent_field_map_and_current_radius(self):
        c=highrate_css64();d=BCHMultiCSSDecoder(c);rng=random.Random(606)
        for q in range(64):
            m=1<<q
            self.assertEqual(d.x_axis.field_syndromes(direct(m,c.sz)),tuple(field(m,i) for i in range(1,13)))
            self.assertEqual(d.z_axis.field_syndromes(direct(m,c.sx)),tuple(field(m,i) for i in range(1,7)))
        for w in range(7):
            for i in range(30):
                x=sum(1<<j for j in rng.sample(range(63),w))|(S if i%2 else 0);z=sum(1<<j for j in rng.sample(range(63),min(w,3)))|(S if i%3 else 0)
                self.assertEqual(d.representative((direct(x,c.sz),direct(z,c.sx))),(x,z&~S))

    def test_arbitrary_consecutive_root_start_and_full_syndrome(self):
        rng=random.Random(42)
        for start in (0,7,60):
            rows=independent_rows(start,6)+(S,);a=BCHAxis(rows,start,3,'detect',hybrid_radius=2)
            for w in range(4):
                for i in range(20):
                    mask=sum(1<<q for q in rng.sample(range(63),w))|(S if i%2 else 0)
                    syn=direct(mask,rows);self.assertEqual(a.field_syndromes(syn),tuple(field(mask,start+j) for j in range(6)));self.assertEqual(a.decode(syn),mask)
            for syn,rep in a._low_table.items():self.assertEqual(direct(rep,rows),syn)
        rows=independent_rows(1,6)+(S,)
        basis=independent_rows(1,6)
        # A check outside the BCH-root row span forces full syndrome validation.
        for q in range(63):
            v=1<<q;b={}
            for r in basis:
                while r:
                    h=r.bit_length()-1
                    if h in b:r^=b[h]
                    else:b[h]=r;break
            while v and v.bit_length()-1 in b:v^=b[v.bit_length()-1]
            if v:break
        a=BCHAxis(rows+(1<<q,),1,3,'detect')
        self.assertEqual(a.field_syndromes(1<<len(rows)),(0,)*6);self.assertIsNone(a.decode(1<<len(rows)))
        with self.assertRaises(ValueError):BCHAxis((S,),1,3,'detect')

    def test_hybrid_and_actual_sector_phase(self):
        c=highrate_css64();table=MultiCSSDecoder(c,3,3);d=BCHMultiCSSDecoder(c,hybrid_radius=2);rng=random.Random(451)
        v=np.random.default_rng(42).normal(size=1<<c.k)+1j*np.random.default_rng(43).normal(size=1<<c.k);v/=np.linalg.norm(v)
        for i in range(120):
            x=sum(1<<q for q in rng.sample(range(64),i%4));z=sum(1<<q for q in rng.sample(range(64),(i//4)%4));a=MultiCSSSector(c,v).pauli(x,z);b=MultiCSSSector(c,v).pauli(x,z);self.assertEqual(d.correct(a),b.correct(table));np.testing.assert_array_equal(a.state,b.state)
        for x,z in [(c.lx[0],0),(0,c.lz[-1]),(c.lx[0],c.lz[0])]:
            q=MultiCSSSector(c,v).pauli(x,z);r=MultiCSSSector(c,v).pauli(x,z).canonicalize();self.assertEqual(d.correct(q),(0,0));np.testing.assert_array_equal(q.state,r.state);self.assertFalse(np.array_equal(q.state,v))

    def test_actual_graph_physical_minimum_weight_and_tie(self):
        c=actual_graph();d=BCHMultiCSSDecoder(c,spectator_x_mask=3,hybrid_radius=2,physical_min_weight=True);rng=random.Random(27)
        for w in range(6):
            for i in range(40):
                x=sum(1<<q for q in rng.sample(range(63),w-1))|S if w and i%2 else sum(1<<q for q in rng.sample(range(63),w))
                syn=direct(x,c.sz);rep=d.decode_x(syn);self.assertIsNotNone(rep);self.assertLessEqual(rep.bit_count(),x.bit_count());self.assertEqual(direct(rep,c.sz),syn);self.assertEqual(c.logical_masks(x^rep,0),(0,0))
        a,b=4276312,9223373137599528960;self.assertEqual(a.bit_count(),6);self.assertEqual(b.bit_count(),6);self.assertEqual((a^b).bit_count(),12);self.assertEqual(direct(a,c.sz),8014637298);self.assertEqual(direct(b,c.sz),8014637298)
        self.assertEqual(d.decode_x(8014637298),a);self.assertEqual(c.logical_masks(a^b,0)[0],229)
        # Test lifted Z spectator explicitly.
        for z in (S,S|1,S|7,7):self.assertEqual(d.decode_z(direct(z,c.sx)),z)

    def test_final_graph_weight11_ambiguity_and_physical_minimum(self):
        r=json.loads((ROOT/'benchmarks/data/qec64-parity-optimized.json').read_text());c=MultiCSSCode(64,*(tuple(map(int,r[k])) for k in ('sx','sz','lx','lz')));t=int(r['selected_mask']);self.assertEqual(t,5123)
        d=BCHMultiCSSDecoder(c,spectator_x_mask=t,hybrid_radius=2,physical_min_weight=True);rng=random.Random(606)
        for w in range(6):
            for i in range(40):
                x=S|sum(1<<j for j in rng.sample([q for q in range(63) if not(t>>q&1)],w-1)) if i%2 and w else sum(1<<j for j in rng.sample(range(63),w))
                syn=direct(x,c.sz);rep=d.decode_x(syn);self.assertIsNotNone(rep);self.assertLessEqual(rep.bit_count(),x.bit_count());self.assertEqual(direct(rep,c.sz),syn);self.assertEqual(c.logical_masks(x^rep,0),(0,0))
        word=(720875165382349831^t)|S;self.assertEqual(word.bit_count(),11);self.assertEqual(c.syndrome(word,0),(0,0));self.assertNotEqual(c.logical_masks(word,0),(0,0))
        a=sum(1<<j for j in [i for i in range(64) if word>>i&1][:5]);b=word^a;s=direct(a,c.sz);self.assertEqual(direct(b,c.sz),s);self.assertEqual((a.bit_count(),b.bit_count()),(5,6));p=d.decode_x(s);self.assertLessEqual(p.bit_count(),5);self.assertEqual(c.logical_masks(a^p,0),(0,0));self.assertNotEqual(c.logical_masks(b^p,0),(0,0))

    def test_malformed_and_unsupported_geometry(self):
        c=highrate_css64();d=BCHMultiCSSDecoder(c)
        for syn in (None,(0,),[0,0],(True,0),(-1,0),(1<<len(c.sz),0),(0,1<<len(c.sx))):
            with self.assertRaises(ValueError):d.representative(syn)
        for kwargs in ({'root_x':63},{'radius_x':7},{'hybrid_radius':3},{'physical_min_weight':True},{'spectator_x_mask':3}):
            with self.assertRaises(ValueError):BCHMultiCSSDecoder(c,**kwargs)
        with self.assertRaises(ValueError):d.correct(MultiCSSSector(actual_graph()))
        with self.assertRaises(ValueError):BCHMultiCSSDecoder(actual_graph())

    def test_retained_receipt_and_source_hashes(self):
        r=json.loads((ROOT/'benchmarks/qec64-highrate-bch-decoder-receipt.json').read_text())
        for p,d in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        self.assertEqual(r['exhaustive_low_weight']['total_masks'],87490);self.assertTrue(r['exhaustive_low_weight']['all_exact_active_representatives'])
        self.assertEqual(sum(v['BCH_admitted_exact'] for v in r['higher_X_radius_panel']),300)
        p=r['physical_graph_X'];self.assertEqual(p['weight6_logical_tie']['shared_syndrome'],8014637298);self.assertEqual(p['weight6_logical_tie']['residual_logical_X_masks'],[0,229]);self.assertEqual(sum(v['physical_residual_logical'] for v in p['physical_weight_panel'][:6]),0)
        final=r['final_graph_X'];self.assertEqual(final['graph_mask'],'0x1403');self.assertEqual(final['weight5_vs6_logical_ambiguity']['residual_logical_X_masks'][0],0);self.assertNotEqual(final['weight5_vs6_logical_ambiguity']['residual_logical_X_masks'][1],0)

if __name__=='__main__':unittest.main()
