from random import Random
import numpy as np
import pytest
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector
from axiom_gtc.information_css_schedule import (edge_layers,base_layers,make_schedule,make_groups,
    event_signatures,observation_game,adaptive_probe_policy,probe_observation,policy_bounds,AdaptiveInformationCircuit)
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64


def small():
    return MultiCSSCode(4,(15,),(15,),(3,5),(5,3))


def fixture(code):
    layers=base_layers(code)
    order=[tuple(range(len(layers[i%2]))) for i in range(4)]
    base,p=make_schedule(code,layers,order)
    base.ideal_certificate(p)
    probes={}
    for a,g in [('Z',[(0,order[0])]),('X',[(1,order[1])]),('ZX',[(0,order[0]),(1,order[1])])]:
        probes[a],p=make_groups(code,layers,g);probes[a].ideal_certificate(p)
    return layers,base,probes


def test_minimum_edge_coloring_exact():
    for rows,n in [((5,7,3),4),((15,),4), (rank_exchange_css64().sz,64), (rank_exchange_css64().sx,64)]:
        layers=edge_layers(rows,n);edges=[edge for layer in layers for edge in layer]
        assert len(edges)==len(set(edges))
        assert set(edges)=={(i,j) for i,r in enumerate(rows) for j in range(n) if r>>j&1}
        assert len(layers)==max(max(r.bit_count() for r in rows),max(sum(r>>j&1 for r in rows) for j in range(n)))
        for layer in layers:
            assert len({i for i,j in layer})==len({j for i,j in layer})==len(layer)


def test_all_small_events_direct_and_pairs():
    c=small();_,base,_=fixture(c);events=event_signatures(base)
    for e in events:
        r=base.execute(faults={e.location:e.pauli})
        assert (r.history,r.x,r.z)==(e.history,e.x,e.z)
    rng=Random(491)
    for _ in range(200):
        a,b=rng.sample(events,2)
        if a.location==b.location:continue
        r=base.execute(faults={a.location:a.pauli,b.location:b.pauli})
        assert (r.history,r.x,r.z)==(a.history^b.history,a.x^b.x,a.z^b.z)


def test_large_schedule_invariants():
    c=rank_exchange_css64();layers,base,probes=fixture(c)
    assert [len(x) for x in layers]==[15,17]
    assert len(base.ticks)==72 and base.counts['cnot']==1406 and base.max_wire==96
    reverse=[tuple(reversed(range(len(layers[i%2])))) for i in range(4)]
    rev,p=make_schedule(c,layers,reverse);rev.ideal_certificate(p)
    assert base.counts==rev.counts
    for s in (base,rev,*probes.values()):
        ev=event_signatures(s)
        for e in Random(123).sample(ev,32):
            r=s.execute(faults={e.location:e.pauli})
            assert (r.history,r.x,r.z)==(e.history,e.x,e.z)


def test_policy_runs_only_observed_branch():
    c=small();_,base,probes=fixture(c);events=event_signatures(base)
    prof=[{k:1e-4 for k in base.counts},{k:2e-5 for k in base.counts}]
    actions,table=adaptive_probe_policy(base,events,probes,prof)
    model=AdaptiveInformationCircuit(base,probes,actions,table)
    assert model.execute().action=='none'
    assert model.execute().extraction_ticks==len(base.ticks)
    for e in events:
        r=model.execute(base_faults={e.location:e.pauli})
        assert r.action==actions.get(e.history,'none')
        assert r.probe_history==probe_observation(e.joint,c,r.action)
        assert (r.x,r.z)==(e.x,e.z)
        assert (r.correction_x,r.correction_z)==table.get((r.base_history,r.probe_history),(0,0))
    with pytest.raises(ValueError):AdaptiveInformationCircuit(base,probes,{0:'ZX'},table)


def test_bounds_against_independent_direct_enumeration():
    c=small();_,base,probes=fixture(c);events=event_signatures(base)
    p={k:0.0003 for k in base.counts};rec=0.0005
    actions,table=adaptive_probe_policy(base,events,probes,[p])
    model=AdaptiveInformationCircuit(base,probes,actions,table)
    bounds=policy_bounds(base,events,probes,actions,table,[p],recovery_rates=[rec])[0]
    p0=np.prod([(1-p[k])**v for k,v in base.counts.items()])
    counts={}
    for e in events:counts[e.location]=counts.get(e.location,0)+1
    lower=0.;mass=p0
    for e in events:
        r=model.execute(base_faults={e.location:e.pauli})
        s=1. if r.action=='none' else np.prod([(1-p[k])**v for k,v in probes[r.action].counts.items()])
        w=p0*p[e.kind]/(1-p[e.kind])/counts[e.location]*s*(1-rec)**((r.correction_x|r.correction_z).bit_count())
        x=r.x^r.correction_x;z=r.z^r.correction_z
        if c.syndrome(x,z)!=(0,0) or c.logical_masks(x,z)!=(0,0):lower+=w
        mass+=w
    assert abs(bounds['lower']-lower)<1e-13
    assert abs(bounds['upper']-(lower+1-mass))<1e-12


def test_physical_recovery_and_forced_gate_fault():
    c=small();_,base,probes=fixture(c);events=event_signatures(base)
    p={k:1e-4 for k in base.counts};actions,table=adaptive_probe_policy(base,events,probes,[p])
    model=AdaptiveInformationCircuit(base,probes,actions,table)
    v=np.array([1.,1j,-1j,-1.])/2
    for e in Random(111).sample(events,32):
        sector=MultiCSSSector(c,v)
        r,g,f=model.apply_to_sector(sector,base_faults={e.location:e.pauli})
        assert (sector.x,sector.z)==(r.x^r.correction_x,r.z^r.correction_z)
        assert g==(r.correction_x|r.correction_z).bit_count() and not f
        if g:
            q=((r.correction_x|r.correction_z)&-(r.correction_x|r.correction_z)).bit_length()-1
            other=MultiCSSSector(c,v)
            _,_,f=model.apply_to_sector(other,base_faults={e.location:e.pauli},recovery_faults={q:'X'})
            assert f==[(q,'X')] and other.x==sector.x^(1<<q) and other.z==sector.z


def test_heldout_and_nofault_decoder():
    c=small();_,base,_=fixture(c);es=event_signatures(base)
    m=observation_game(es,[{k:0.001 for k in base.counts}],base.counts)
    assert m['table'][0]==(0,0)
    assert 0<=m['loss'][0]<=1 and m['optimal_loss'][0]<=m['loss'][0]+1e-15


def test_pair_fallback_matches_brute_force_and_abstains():
    from itertools import combinations
    from collections import defaultdict
    from axiom_gtc.information_css_schedule import TwoEventHistoryFallback
    c=small();_,base,_=fixture(c);events=event_signatures(base)
    p={k:0.0007 for k in base.counts};fallback=TwoEventHistoryFallback(events,[p],base.counts,max_pairs=100000)
    known={e.history for e in events}
    # Independent exhaustive enumeration of all allowed pairs on the small code.
    classes=defaultdict(lambda:defaultdict(float))
    reps=defaultdict(dict)
    for a,b in combinations(events,2):
        h=a.history^b.history
        if not h or h in known or a.location==b.location:continue
        d=lambda k: 15 if k=='cnot' else 3 if k in ('idle','correlated_idle') else 1
        j=a.joint^b.joint;x=a.x^b.x;z=a.z^b.z
        classes[h][j]+=1/(d(a.kind)*d(b.kind))
        old=reps[h].get(j)
        if old is None or ((x|z).bit_count(),x,z)<((old[0]|old[1]).bit_count(),*old):reps[h][j]=(x,z)
    assert classes
    for h,masses in classes.items():
        x,z,yes=fallback.query(h);assert yes
        a,b=c.syndrome(x,z);u,v=c.logical_masks(x,z)
        j=a|(b<<len(c.sz))|(u<<(len(c.sx)+len(c.sz)))|(v<<(len(c.sx)+len(c.sz)+c.k))
        assert abs(masses[j]-max(masses.values()))<1e-10
    limited=TwoEventHistoryFallback(events,[p],base.counts,max_pairs=1)
    assert any(not limited.query(h)[2] for h in classes)


def test_frozen_rank_exchange_entrypoint():
    from collections import Counter
    from axiom_gtc.information_css_schedule import rank_exchange_information_circuit
    model=rank_exchange_information_circuit()
    assert model.code.n==64 and model.code.k==12
    assert {k:v for k,v in Counter(model.actions.values()).items()}=={'none':10290,'Z':780,'ZX':57}
    assert model.execute().extraction_ticks==72
    assert model.execute().extraction_cnots==1406
    assert model.pair_fallback is not None
