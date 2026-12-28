from random import Random
from axiom_gtc.selective_cat_spacetime_qec import *
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector
from axiom_gtc.streamed_information_qec import quotient
from axiom_gtc.information_css_schedule import event_signatures


def small():return MultiCSSCode(4,(15,),(15,),(3,5),(5,3))


def test_temporal_and_joint_primary_canonical_pullback():
    c=small()
    for s in (temporal_base(c,(('X',(0,)),('Z',(0,))),2),
              joint_order_schedule(c,(1,0),2,17),joint_order_schedule(c,(0,1),2,17)):
        assert s.counts['cnot']==8
        for q in range(c.n):
            for x,z in [(1<<q,0),(0,1<<q)]:
                r=s.execute(x,z);assert(r.history,r.x,r.z)==(quotient(c,x,z)&3,x,z)


def test_selective_cat_actual_rejection_and_canonical_retry():
    c=small();base=SelectiveCatBase(c,fast_groups(c),selected=('X',0),segments=4,width=6)
    ev,n=base.effective_events();assert n>0
    e=next(e for e in event_signatures(base.nominal) if e.history&base.flags)
    r=base.execute_detailed(faults={e.location:e.pauli})
    assert r.retries==1 and not r.aborted and (r.x,r.z)==(0,0) and r.history&base.marker
    for e in Random(123).sample(ev,64):
        rr=base.execute(faults={e.location:e.pauli})
        assert(rr.history,rr.x,rr.z)==(e.history,e.x,e.z)


def test_verified_single_check_probe_actual_rejection_and_containment():
    c=rank_exchange_css64();p=HeraldedProbeSchedule(c,'Z',17)
    ev,n=p.effective_events();assert n>0
    r1={0}
    for q in range(c.n):
        for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]:r1.add(quotient(c,x,z))
    assert all(e.joint in r1 for e in ev if e.kind!='correlated_idle')
    e=next(e for e in event_signatures(p.nominal) if e.history&p.flags)
    r=p.execute_detailed(faults={e.location:e.pauli})
    assert r.retries==1 and r.history&p.marker and (r.x,r.z)==(0,0)
    rr=p.execute_detailed(faults={e.location:e.pauli},retry_faults={e.location:e.pauli})
    assert rr.aborted


def test_actual_guarded_spacetime_entrypoint():
    m=rank_exchange_guarded_spacetime(limit=4);c=m.code
    e=next(e for e in event_signatures(m.model.base) if isinstance(m.model.probes.get(m.model.actions.get(e.history,'none')),HeraldedProbe))
    a=m.model.actions[e.history];p=m.model.probes[a].schedule
    f=next(f for f in event_signatures(p.nominal) if f.history&p.flags)
    state=MultiCSSSector(c)
    r,g,events=m.apply_to_sector(state,base_faults={e.location:e.pauli},potential_probe_faults={a:{f.location:f.pauli}})
    assert r['action']==a and r['retries']==1 and not r['aborted'] and not events
    assert g==(r['correction_x']|r['correction_z']).bit_count()
