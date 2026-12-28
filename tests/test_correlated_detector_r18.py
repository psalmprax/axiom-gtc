from random import Random
from itertools import product,combinations
from collections import defaultdict
import pytest
from axiom_gtc.categorical_order_decoder import CategoricalOrderDecoder
from axiom_gtc.correlated_detector_qec import *
from axiom_gtc.binomial_bicycle_bound import *
from axiom_gtc.external_bicycle_qec import translation_parallel_extraction,bb_native_extraction

def test_exact_order_three_matches_bruteforce_categorical():
    rng=Random(1701)
    for _ in range(12):
        loc=[]
        for i in range(6):
            keys=set((rng.randrange(16),rng.randrange(4)) for j in range(3))-{(0,0)}
            loc.append({q:.03*(1+rng.randrange(3)) for q in keys})
        # Deliberately repeated signatures, distinct physical locations.
        loc[0][(1,1)]=.05;loc[1][(1,1)]=.07;loc[2][(1,1)]=.04
        dec=CategoricalOrderDecoder(4,2,loc)
        mass=defaultdict(lambda:defaultdict(float))
        for w in range(1,4):
            for ids in combinations(range(len(loc)),w):
                for vs in product(*(loc[i].items() for i in ids)):
                    d=v=0;prob=1.
                    for i,((a,b),p) in zip(ids,vs):
                        d^=a;v^=b;prob*=p/(1-sum(loc[i].values()))
                    mass[d][v]+=prob
        for d in range(1,16):
            logical,c,_,_,status=dec.decode(d)
            if not mass[d]:assert status==1;continue
            best=max(mass[d].values());assert status==0
            assert abs(mass[d][logical]-best)<1e-12
            assert abs(c-best/sum(mass[d].values()))<1e-12
        dec.close()

@pytest.mark.parametrize('which',['shear','bb'])
def test_joint_detectors_match_forward_physical_circuit(which):
    s,r,_=translation_parallel_extraction('shear8',ancillas=52) if which=='shear' else bb_native_extraction(72)
    es=event_signatures(s);rng=Random(19);c=s.code
    for axis in ('X','Z'):
        for joint in (False,True):
            view=detector_view(s,r,axis,3,joint)
            for _ in range(64):
                x=z=det=lg=0;ys=[]
                for t in range(3):
                    e=rng.choice(es);out=s.execute(x,z,{e.location:e.pauli});ys.append(out.history);x,z=out.x,out.z
                    d,v=view.error_column(e.history,e.joint,t);det^=d;lg^=v
                q=rng.randrange(c.n);d,v=view.readout_column(q);det^=d;lg^=v
                j=quotient(c,x^(1<<q),z) if axis=='X' else quotient(c,x,z^(1<<q))
                assert view.observation(ys,j)==(det,lg)

def test_binomial_group_witness_and_bound():
    # A binomial on Z_4 x Z_8, a rank-positive weight-four companion.
    from random import Random
    rng=Random(180061);hits=0
    for _ in range(100):
        a=1|(1<<rng.randrange(1,32));b=sum(1<<q for q in rng.sample(range(32),4))
        sx,sz=group_css_rows((4,8),a,b);k=64-len(sx)-len(sz)
        if k:
            w=binomial_witness((4,8),a,b);assert w['logical']==k and reduce_word(w['witness'],span_basis(sx))
            assert all(not (w['witness']&z).bit_count()&1 for z in sz)
            assert w['cycles']>=k//2;hits+=1
    assert hits>0 and weight_six_no_go_64_12()['maximum_distance_upper_bound']==4


def test_categorical_path_weight_matches_injective_bruteforce():
    import math
    from axiom_gtc.categorical_path_score import CategoricalPathScore
    loc=[{(1,1):.2,(2,2):.1},{(1,1):.1,(4,1):.15},{(2,2):.1,(4,1):.2}]
    keys=[(1,1),(2,2),(4,1)]
    s=CategoricalPathScore(loc,keys)
    for count in range(1,4):
        for ids in combinations(range(3),count):
            w=0.
            for path in product(range(len(loc)),repeat=count):
                if len(set(path))<count:continue
                p=1.
                for i,l in zip(ids,path):p*=loc[l].get(keys[i],0)/(1-sum(loc[l].values()))
                w+=p
            a,valid=s.score(ids);assert valid
            assert abs(math.exp(a)-w)<1e-12

@pytest.mark.parametrize('shared',[False,True])
def test_actual_flag_hooks_and_detector_boundary(shared):
    from axiom_gtc.selective_fault_flags import flagged_parallel_base,shared_flag_parallel_base
    b,r,_=translation_parallel_extraction('shear8',ancillas=52,seed=1)
    s,r,info=shared_flag_parallel_base(b,r,2) if shared else flagged_parallel_base(b,r,12)
    assert s.obs_limit>b.obs_limit
    assert info['ideal']['all_check_and_flag_pullbacks_exact']
    es=event_signatures(s);c=s.code;prng=Random(81)
    for axis in ('X','Z'):
        for joint in (False,True):
            v=detector_view(s,r,axis,3,joint)
            assert len(v.history_positions)>len(v.positions)
            for _ in range(32):
                x=z=d=lg=0;ys=[]
                for t in range(3):
                    e=prng.choice(es);o=s.execute(x,z,{e.location:e.pauli});ys.append(o.history);x,z=o.x,o.z
                    q,w=v.error_column(e.history,e.joint,t);d^=q;lg^=w
                assert v.observation(ys,quotient(c,x,z))==(d,lg)

def test_lifted_product_commutes_and_check_weight():
    from axiom_gtc.lifted_product_qec import lifted_product_rows
    for A,B in [((1,3,5,2),(2,1,3,2)),((0,3,5,0),(3,2,1,4))]:
        sx,sz=lifted_product_rows((4,2),A,B)
        assert all(not (x&z).bit_count()&1 for x in sx for z in sz)
        assert max(map(int.bit_count,sx+sz))<=6


def test_deep_path_uniquely_decodes_disjoint_signature_quintuple():
    loc=[{(1<<i,(1 if i%2 else 2)):.02} for i in range(5)]
    d=CategoricalOrderDecoder(5,2,loc,order=5)
    v,p,n,checks,status=d.decode(31)
    assert status==0 and v==2 and p==1. and n==1
    e=CategoricalOrderDecoder(5,2,loc,order=4)
    assert e.decode(31)[-1]==1


def test_crossing_order_receipt_has_exact_pullbacks():
    from pathlib import Path
    import json
    catalog=json.loads((Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry/cross-order-finalists.json').read_text())
    for name,v in catalog.items():
        s,r,c=translation_parallel_extraction(v['recipe'],ancillas=v['width'],redundant=True,direction_order=v['order'])
        assert c['all_check_and_flag_pullbacks_exact'] and s.counts['cnot']==512
        for q in (0,7,31,32,63):
            for x,z in [(1<<q,0),(0,1<<q)]:
                o=s.execute(x,z);assert(o.history,o.x,o.z)==(r(quotient(s.code,x,z)),x,z)


def test_fault_aware_runtime():
    from axiom_gtc.external_bicycle_qec import fault_aware_parallel_geometry
    for v in ('seed1','cross2'):
        q=fault_aware_parallel_geometry(variant=v,beam=32)
        o=q.execute()
        assert q.code.n==64 and q.code.k==12 and q.model.base.max_wire==128
        assert o['known'] and o['cnots']==512 and o['ticks']==10
