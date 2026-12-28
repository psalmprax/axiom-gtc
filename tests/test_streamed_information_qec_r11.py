from random import Random
from itertools import combinations
from collections import defaultdict
import pytest
import numpy as np
from axiom_gtc.streamed_information_qec import *
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector

def small():return MultiCSSCode(4,(15,),(15,),(3,5),(5,3))

def test_streamed_ancilla_lifetimes_and_check_pullback():
    c=rank_exchange_css64()
    for width,seeds,axes,ticks in [(13,(20,9),'ZX',78),(17,(0,17),'XZ',65),(20,(7,16),'ZX',47)]:
        b,pos,sentinel,cert=sentinel_base(c,width,seeds,axes,0)
        assert b.max_wire==64+width and len(b.ticks)==ticks
        assert b.counts['cnot']==703 and b.counts['prep']==b.counts['readout']==52
        assert len(pos)==52 and len(set(pos))==52 and not sentinel
        for e in Random(123).sample(event_signatures(b),64):
            r=b.execute(faults={e.location:e.pauli})
            assert (r.history,r.x,r.z)==(e.history,e.x,e.z)
        for q in range(64):
            for x,z in [(1<<q,0),(0,1<<q)]:
                r=b.execute(x,z)
                assert(r.history,r.x,r.z)==(project(quotient(c,x,z),pos),x,z)


def test_single_probe_actual_pullback_and_information_only():
    c=small();p=candidate_probes(c,1,1,2)
    for name,pr in p.items():
        for q in range(c.n):
            for x,z in [(1<<q,0),(0,1<<q)]:
                r=pr.schedule.execute(x,z)
                assert (r.history,r.x,r.z)==(pr.observe(quotient(c,x,z)),x,z)
    with pytest.raises(ValueError):Probe(p['ZX'].schedule,(0,0))


def test_bucket_counts_exact_and_distinct_locations():
    c=small();b,p=streamed_schedule(c,[('Z',(0,),1),('X',(0,),2)],1)
    events=event_signatures(b);groups=aggregate_mechanisms(events)
    assert sum(v.count for g in groups.values() for v in g)==len(events)
    raw=defaultdict(list)
    for e in events:raw[e.history,e.joint,e.kind].append(e)
    for h,gg in groups.items():
        for h2,g2 in groups.items():
            for a in gg:
                for z in g2:
                    aa=raw[h,a.joint,a.kind];bb=raw[h2,z.joint,z.kind]
                    count=sum(e.location!=f.location for e in aa for f in bb)
                    assert pair_multiplicity(a,z)==count
                    if count:
                        x,zmask=pair_representative(a,z)
                        assert quotient(c,x,zmask)==a.joint^z.joint


def test_branch_map_matches_brute_force_base_and_follow():
    c=small();b,p=streamed_schedule(c,[('Z',(0,),1),('X',(0,),2)],1)
    es=event_signatures(b);pr=candidate_probes(c,1,3,4)
    profile={k:0.0007 for k in b.counts};profiles=[profile]
    ac,ta=select_probes(b,es,pr,profiles)
    # Force all nonzero histories to probe both axes in this independent
    # small-system test, ensuring cross-stage mechanisms are exercised.
    ac={h:'ZX' for h in range(1,1<<b.obs_limit)}
    dec=BranchMAP(b,es,pr,ac,ta,profiles)
    follow=event_signatures(pr['ZX'].schedule)
    expected=defaultdict(lambda:defaultdict(float))
    w={k:profile[k]/(1-profile[k])/domain_size(k) for k in b.counts}
    obs=pr['ZX'].observe
    for e in es:
        if e.history:
            expected[e.history,obs(e.joint)][e.joint]+=w[e.kind]
            for f in follow:
                expected[e.history,obs(e.joint)^f.history][e.joint^f.joint]+=w[e.kind]*w[f.kind]
    for e,f in combinations(es,2):
        h=e.history^f.history
        if h and e.location!=f.location:
            j=e.joint^f.joint;expected[h,obs(j)][j]+=w[e.kind]*w[f.kind]
    assert expected
    for (h,q),classes in expected.items():
        x,z,yes=dec.correction(h,q);assert yes
        j=quotient(c,x,z)
        assert abs(classes[j]-max(classes.values()))<1e-13
    assert dec.correction(0,0)==(0,0,True)


def test_runtime_selected_probes_and_physical_recovery():
    model=rank_exchange_streamed_circuit(13,order2=False);c=model.code
    assert model.execute().action=='none' and model.execute().extraction_ticks==78
    assert model.execute().extraction_cnots==703
    events=event_signatures(model.base);rng=Random(32)
    for e in rng.sample(events,64):
        sector=MultiCSSSector(c)
        r,g,f=model.apply_to_sector(sector,base_faults={e.location:e.pauli})
        assert r.action==model.actions.get(e.history,'none')
        assert (r.x,r.z)==(e.x,e.z)
        assert (sector.x,sector.z)==(r.x^r.correction_x,r.z^r.correction_z)
        assert g==(r.correction_x|r.correction_z).bit_count() and not f


def test_probe_policy_and_first_order_bound_unchanged_under_no_fault():
    c=small();b,p=streamed_schedule(c,[('Z',(0,),1),('X',(0,),2)],1);es=event_signatures(b);pr=candidate_probes(c,1,3,4)
    profile={k:1e-4 for k in b.counts};ac,ta=select_probes(b,es,pr,[profile])
    bound=exact_one_bounds(b,es,pr,ac,ta,[profile],[1e-4])[0]
    assert 0<=bound['lower']<=bound['upper']<=1
    assert ac[0]=='none' and ta[0,0]==(0,0)
    assert all(0<=q<1<<(0 if ac[h]=='none' else pr[ac[h]].schedule.obs_limit) for h,q in ta)
