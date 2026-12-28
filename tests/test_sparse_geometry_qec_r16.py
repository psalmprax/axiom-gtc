from random import Random
from itertools import combinations
import json
from pathlib import Path
from axiom_gtc.sparse_geometry_qec import *
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.spacetime_information_qec import SpacetimeDecoder
from axiom_gtc.multi_css_sector import MultiCSSCode


def test_group_algebra_commutes_and_transpose():
    for l,m in [(1,32),(4,8),(2,15),(3,10)]:
        rng=Random(l*m);a=sum(1<<j for j in rng.sample(range(l*m),4));b=sum(1<<j for j in rng.sample(range(l*m),4))
        assert convolution(a,b,l,m)==convolution(b,a,l,m)
        A=translates(a,l,m);AT=translates(a,l,m,True)
        for i in range(l*m):
            for j in range(l*m):assert (A[i]>>j&1)==(AT[j]>>i&1)
        sx,sz=bicycle_rows(l,m,a,b)
        assert not any((x&z).bit_count()&1 for x in sx for z in sz)


def test_logical_pairing_and_span_coordinates():
    c=css_from_rows(4,(15,),(15,))
    assert c.k==2
    assert all(((x&z).bit_count()&1)==(i==j) for i,x in enumerate(c.lx) for j,z in enumerate(c.lz))
    rows=(3,5,9)
    for mask in range(8):
        v=0
        for i,r in enumerate(rows):
            if mask>>i&1:v^=r
        assert span_coordinates(v,rows)==mask


def test_distance_certificate_independent_brute_small():
    c=css_from_rows(4,(15,),(15,))
    for stabs,checks in ((c.sx,c.sz),(c.sz,c.sx)):
        b=span_basis(stabs);weights=[]
        for v in range(1,1<<c.n):
            if not any((v&r).bit_count()&1 for r in checks) and reduce_word(v,b):weights.append(v.bit_count())
        d=exact_distance_through(stabs,checks,c.n,4);assert d['lower']==d['upper']==min(weights)==2


def test_frozen_sparse_candidate_distance_and_actual_measurement():
    root=Path(__file__).resolve().parents[1]
    result=json.loads((root/'docs/evidence/axiom-r16-sparse-code/search.json').read_text())
    row=result['finalists'][result['selected']['risk']]
    c=MultiCSSCode(64,tuple(row['sx']),tuple(row['sz']),tuple(row['lx']),tuple(row['lz']))
    assert(c.n,c.k)==(64,12) and sum(x.bit_count() for x in c.sx+c.sz)==row['optimized_gates']
    assert distance_certificate(c.sx,c.sz,64,2)['witness'] is None
    assert distance_certificate(c.sz,c.sx,64,2)['witness'] is None
    m,ev=build_sparse_model(c,seeds=(3,9))
    for e in Random(123).sample(ev,32):
        r=m.base.execute(faults={e.location:e.pauli});assert(r.history,r.x,r.z)==(e.history,e.x,e.z)


def test_redundant_response_actual_forward_and_filter():
    c=css_from_rows(4,(15,),(15,))
    # Use small physical mock width by building the 64-data case here:
    # group_ticks intentionally enforces width<=n.
    root=Path(__file__).resolve().parents[1]
    r=json.loads((root/'docs/evidence/axiom-r16-sparse-code/search.json').read_text())
    row=r['finalists'][r['selected']['risk']]
    c=MultiCSSCode(64,tuple(row['sx']),tuple(row['sz']),tuple(row['lx']),tuple(row['lz']))
    a=c.sz[0]^c.sz[1];b=c.sx[0]^c.sx[1]
    m,ev,response=build_redundant_model(c,[('Z',a),('X',b)])
    assert m.base.obs_limit==54
    for q in range(64):
        for x,z in [(1<<q,0),(0,1<<q)]:
            v=m.base.execute(x,z);assert(v.history,v.x,v.z)==(response(quotient(c,x,z)),x,z)
    d=SpacetimeDecoder(m,beam=32,incoming_response=response)
    assert d.correction(0,0,0,'none','none').known
    # Redundant probe measures real product parity, not a terminal oracle.
    co=span_coordinates(a,c.sz);p=direct_parity_probe(c,'Z',a,co)
    for q in range(64):
        v=p.schedule.execute(1<<q,0);assert v.history==p.observe(quotient(c,1<<q,0))


def test_frozen_sparse_redundant_runtime_entrypoint():
    m=sparse_geometry_spacetime_circuit('redundant',beam=32)
    assert (m.code.n,m.code.k)==(64,12)
    r=m.execute();assert r['known'] and not r['aborted'] and (r['correction_x'],r['correction_z'])==(0,0)
    assert r['cnots']==468 and r['ticks']==40
