from random import Random
from itertools import combinations
from collections import defaultdict
import pytest
import numpy as np
from axiom_gtc.confirmed_information_qec import *
from axiom_gtc.streamed_information_qec import (streamed_schedule,candidate_probes,select_probes,quotient)
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector

def small():return MultiCSSCode(4,(15,),(15,),(3,5),(5,3))

def test_flagged_probe_actual_hook_and_ideal_preservation():
    c=small();p=flagged_probe(c,(0,1),2,(1,2))
    assert p.schedule.max_wire==6 and p.schedule.obs_limit==4
    assert p.schedule.counts['cnot']==12 # 8 data, 4 flag couplings
    for q in range(c.n):
        for x,z in [(1<<q,0),(0,1<<q)]:
            r=p.schedule.execute(x,z);assert(r.history,r.x,r.z)==(p.observe(quotient(c,x,z)),x,z)
    events=event_signatures(p.schedule)
    # A syndrome-target Z hook during the Z check must be observed in
    # at least one of the flags for the actual intermediate data CNOTs.
    hooks=[e for e in events if e.kind=='cnot' and e.pauli=='IZ' and e.history>>2 and e.z.bit_count()>=2]
    assert hooks
    for e in events:
        r=p.schedule.execute(faults={e.location:e.pauli});assert(r.history,r.x,r.z)==(e.history,e.x,e.z)


def test_conditional_bayesian_decoder_matches_independent_exhaustion():
    c=small();base,p=streamed_schedule(c,[('Z',(0,),1),('X',(0,),2)],1)
    es=event_signatures(base);confirm=candidate_probes(c,1,3,4)
    first={'ZX':flagged_probe(c,(0,1),2,(3,4))}
    prof={k:0.0007 for k in base.counts};acts={h:'ZX' for h in range(1,1<<base.obs_limit)}
    dec=ConfirmationMAP(base,es,first,acts,{(0,0):(0,0)},confirm,policy='always',profiles=[prof])
    fs=event_signatures(first['ZX'].schedule);cs=event_signatures(confirm['ZX'].schedule)
    expected=defaultdict(lambda:defaultdict(float))
    w={k:prof[k]/(1-prof[k])/domain_size(k) for k in base.counts}
    po=first['ZX'].observe;co=confirm['ZX'].observe
    for e in es:
        if e.history:
            expected[e.history,po(e.joint),co(e.joint)][e.joint]+=w[e.kind]
            for f in fs:
                j=e.joint^f.joint
                expected[e.history,po(e.joint)^f.history,co(j)][j]+=w[e.kind]*w[f.kind]
            for f in cs:
                j=e.joint^f.joint
                expected[e.history,po(e.joint),co(e.joint)^f.history][j]+=w[e.kind]*w[f.kind]
    for e,f in combinations(es,2):
        h=e.history^f.history
        if h and e.location!=f.location:
            j=e.joint^f.joint
            expected[h,po(j),co(j)][j]+=w[e.kind]*w[f.kind]
    assert expected
    for (h,q,r),classes in expected.items():
        x,z,yes=dec.correction(h,q,r,'ZX');assert yes
        j=quotient(c,x,z)
        assert abs(classes[j]-max(classes.values()))<1e-13
    assert dec.correction(0,0,0,'none')==(0,0,True)


def test_actual_three_stage_execution_with_faults():
    c=small();b,p=streamed_schedule(c,[('Z',(0,),1),('X',(0,),2)],1)
    es=event_signatures(b);pr=candidate_probes(c,1,3,4)
    prof={k:.0007 for k in b.counts};acts={h:'ZX' for h in range(1,1<<b.obs_limit)}
    flagged={'ZX':flagged_probe(c,(0,1),2,(3,4))}
    dec=ConfirmationMAP(b,es,flagged,acts,{(0,0):(0,0)},pr,policy='always',profiles=[prof])
    m=ConfirmedInformationCircuit(b,flagged,pr,acts,dec)
    assert m.execute().extraction_ticks==len(b.ticks)
    first=event_signatures(flagged['ZX'].schedule);last=event_signatures(pr['ZX'].schedule);rng=Random(423)
    for e in rng.sample([e for e in es if e.history],32):
        f=rng.choice(first);g=rng.choice(last)
        r=m.execute(base_faults={e.location:e.pauli},potential_probe_faults={'ZX':{f.location:f.pauli}},
                    potential_confirmation_faults={'ZX':{g.location:g.pauli}})
        j=e.joint^f.joint
        assert r.history==e.history and r.probe_history==flagged['ZX'].observe(e.joint)^f.history
        assert r.confirmation_history==pr['ZX'].observe(j)^g.history
        assert(r.x,r.z)==(e.x^f.x^g.x,e.z^f.z^g.z)
        sector=MultiCSSSector(c)
        r2,gates,errors=m.apply_to_sector(sector,base_faults={e.location:e.pauli},potential_probe_faults={'ZX':{f.location:f.pauli}},potential_confirmation_faults={'ZX':{g.location:g.pauli}})
        assert r==r2 and not errors and gates==(r.correction_x|r.correction_z).bit_count()
        assert(sector.x,sector.z)==(r.x^r.correction_x,r.z^r.correction_z)


def test_frozen_64_data_no_fault_path_and_actual_conditional():
    m=rank_exchange_confirmed_circuit(20,flag_first=False,policy='adaptive')
    assert(m.code.n,m.code.k,m.base.max_wire)==(64,12,84)
    clean=m.execute();assert clean.action==clean.confirmation=='none'
    assert(clean.extraction_cnots,clean.extraction_ticks)==(703,47)
    es=event_signatures(m.base);e=next(e for e in es if m.actions.get(e.history,'none')!='none')
    r=m.execute(base_faults={e.location:e.pauli})
    assert r.action==m.actions[e.history] and r.confirmation==m.decoder.confirmation(r.history,r.probe_history)
    assert (r.x,r.z)==(e.x,e.z)


def test_flagged_confirmation_actual_readouts_and_width():
    m=rank_exchange_confirmed_circuit(20,policy='always',flag_confirmation=True)
    assert m.confirmations['ZX'].schedule.max_wire==84
    assert m.confirmations['ZX'].schedule.obs_limit==104
    e=next(e for e in event_signatures(m.base) if m.actions.get(e.history,'none')!='none')
    s=m.confirmations['ZX'].schedule
    f=next(f for f in event_signatures(s) if f.history>>52)
    o=m.execute(base_faults={e.location:e.pauli},potential_confirmation_faults={'ZX':{f.location:f.pauli}})
    assert o.confirmation=='ZX' and o.confirmation_history>>52
    assert(o.x,o.z)==(e.x^f.x,e.z^f.z)
