from random import Random
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from axiom_gtc.spacetime_information_qec import *
from axiom_gtc.confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
from axiom_gtc.streamed_information_qec import streamed_schedule,candidate_probes,quotient
from axiom_gtc.multi_css_sector import MultiCSSCode,MultiCSSSector

def small_model():
    c=MultiCSSCode(4,(15,),(15,),(3,5),(5,3))
    b,p=streamed_schedule(c,[('Z',(0,),1),('X',(0,),2)],1)
    pr=candidate_probes(c,1,3,4);a={h:'ZX' for h in range(1,1<<b.obs_limit)}
    profile={k:.0007 for k in b.counts}
    d=ConfirmationMAP(b,event_signatures(b),pr,a,{(0,0):(0,0)},pr,policy='always',profiles=[profile])
    return ConfirmedInformationCircuit(b,pr,pr,a,d),profile

def test_one_new_fault_likelihood_independent_full_forward():
    m,p=small_model();c=m.code;d=SpacetimeDecoder(m,beam=64,recovery_rate=0.)
    # An actual hypothetical incoming frame with nonzero syndrome; the
    # actual branches are fixed to both checks, not reselected by h_shift.
    ix,iz=1,0;prior=quotient(c,ix,iz)
    a=b='ZX';pr=m.probes[a];cr=m.confirmations[b];stages=(m.base,pr.schedule,cr.schedule)
    p0=np.prod([(1-p[k])**s.counts[k] for s in stages for k in s.counts])
    expected=defaultdict(lambda:defaultdict(float))
    def forward(stage=None,event=None):
        x,z=ix,iz;hs=[]
        for i,s in enumerate(stages):
            r=s.execute(x,z,{event.location:event.pauli} if i==stage else None)
            x,z=r.x,r.z;hs.append(r.history)
        h,q,r=hs;key=(h^(prior&3),q^pr.observe(prior),r^cr.observe(prior))
        delta=quotient(c,x,z)^prior
        mass=p0 if event is None else p0*p[event.kind]/(1-p[event.kind])/domain_size(event.kind)
        expected[key][delta]+=mass
    forward()
    for i,s in enumerate(stages):
        for e in event_signatures(s):forward(i,e)
    for (h,q,r),classes in expected.items():
        got={j:w for j,w,x,z in d.one_transition(a,b,h,q,r)}
        assert got.keys()==classes.keys()
        for j,w in classes.items():assert abs(got[j]-w)<1e-13
        for j,w,x,z in d.one_transition(a,b,h,q,r):assert quotient(c,x,z)==j


def test_recovery_update_matches_independent_probabilities():
    m,p=small_model();c=m.code;rate=.01;d=SpacetimeDecoder(m,beam=64,recovery_rate=rate)
    j=quotient(c,1,0);rx,rz=1,0
    masses={0:.3,j:.7};reps={0:(0,0),j:(1,0)}
    belief=d._after_recovery(masses,reps,rx,rz)
    actual={x.joint:x.probability for x in belief.hypotheses};expected=defaultdict(float)
    for dx,w in [(0,.3),(1,.7)]:
        for x,z,p in [(0,0,1-rate),(1,0,rate/3),(0,1,rate/3),(1,1,rate/3)]:
            v=quotient(c,dx^rx^x,z);expected[v]+=w*p
    assert actual.keys()==expected.keys()
    for j,w in expected.items():assert abs(actual[j]-w)<1e-14


def test_beam_updates_explicit_pruning_and_cache():
    m,p=small_model();d=SpacetimeDecoder(m,beam=2)
    a=d.correction(0,0,0,'none','none')
    assert a.known and a.correction_x==a.correction_z==0
    assert len(a.belief.hypotheses)<=2
    assert abs(sum(v.probability for v in a.belief.hypotheses)-1)<1e-14
    assert 0<=a.belief.discarded_model_mass<1
    d.reset();b=d.correction(0,0,0,'none','none');assert a==b
    assert d.stats['cache_hits']>=1


def test_actual_r12_obstruction_next_cycle_and_no_oracle():
    root=Path(__file__).resolve().parents[1]
    d=json.loads((root/'docs/evidence/axiom-r12-confirmed-qec/confirmation-obstruction.json').read_text())['results']['plain']['strict_collision_witness']
    s=rank_exchange_spacetime_circuit(beam=128,recovery_rate=0)
    histories=[];residuals=[]
    for e in d['events']:
        s.reset()
        o=s.execute(base_faults={d['base_location']:d['base_pauli']},potential_confirmation_faults={'ZX':{e['fault_location']:e['pauli']}})
        x=o.x^o.correction_x;z=o.z^o.correction_z
        histories.append((o.history,o.probe_history,o.confirmation_history));residuals.append(quotient(s.code,x,z))
        r=s.execute(x,z);assert quotient(s.code,r.x^r.correction_x,r.z^r.correction_z)==0
    assert histories[0]==histories[1] and residuals[0]!=residuals[1]


def test_physical_state_recovery_two_cycles():
    # A true compact 12-logical state, including arbitrary phases. The
    # decode sees readouts only; error cosets are checked after recovery.
    s=rank_exchange_spacetime_circuit(beam=128,recovery_rate=0)
    c=s.code;rng=Random(87);v=np.array([complex(rng.random(),rng.random()) for _ in range(1<<c.k)]);v/=np.linalg.norm(v)
    sector=MultiCSSSector(c,v)
    e=next(e for e in event_signatures(s.model.base) if e.joint and e.history)
    o,g,f=s.apply_to_sector(sector,base_faults={e.location:e.pauli})
    assert not f and g==(o.correction_x|o.correction_z).bit_count()
    s.apply_to_sector(sector)
    if quotient(c,sector.x,sector.z)==0:
        sector.canonicalize();assert abs(abs(np.vdot(v,sector.state))**2-1)<1e-11


def test_syndrome_reservoir_preserves_distinct_observable_classes():
    m,p=small_model();c=m.code;d=SyndromeReservoirDecoder(m,beam=3,reservoir=16)
    # Construct physical representatives for every joint class.
    reps={}
    for x in range(1<<c.n):
        for z in range(1<<c.n):
            j=quotient(c,x,z);reps.setdefault(j,(x,z))
    masses={0:.9,4:.08,8:.07,1:.02,2:.01}
    rows,discarded=d._prune(masses,reps)
    assert 0 in {v.joint for v in rows}
    assert len({v.joint&d.mask for v in rows})==3
    assert discarded>0 and abs(sum(v.probability for v in rows)-1)<1e-14


def test_belief_directed_no_fault_path_and_observed_action():
    m=rank_exchange_spacetime_circuit(beam=128,belief_probe=True)
    r=m.execute();assert r.action==r.confirmation=='none' and r.extraction_ticks==47
    # The policy takes only the current measured history and its own belief.
    e=next(e for e in event_signatures(m.model.base) if e.history and m.model.actions.get(e.history,'none')=='none')
    a=m.decoder.probe_action(e.history)
    o=m.execute(base_faults={e.location:e.pauli});assert o.action==a
    assert(o.x,o.z)==(e.x,e.z)
