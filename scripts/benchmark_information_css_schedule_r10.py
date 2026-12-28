"""Reproducible finite design game and matched held-out noisy replay."""
import argparse,json,math,time,hashlib
from pathlib import Path
from random import Random
from collections import defaultdict
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.information_css_schedule import (base_layers,make_schedule,event_signatures,observation_game,HistoryCorrection)
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.noisy_css_trajectory import logical_probe_state,_physical_pauli,noise_profile

KINDS=('cnot','prep','readout','idle','correlated_idle')
def profile(*v):return dict(zip(KINDS,v))
TRAIN=[profile(1e-6,1e-6,1e-6,1e-6,1e-6),
       profile(2e-5,5e-6,5e-6,2e-6,1e-6),
       profile(3e-6,1e-6,1e-6,1e-6,8e-6),
       profile(1e-6,1e-5,2e-5,3e-6,1e-7)]
HOLD=[profile(6e-6,2e-6,8e-6,4e-6,2e-6),
      profile(1e-7,1e-7,1e-7,1e-7,1e-7),
      profile(1e-5,2e-6,3e-6,1e-5,5e-6),
      profile(3e-5,1e-5,4e-5,5e-7,2e-7)]
def slim(m):return {k:v for k,v in m.items() if k!='table'}
def packed(code,x,z):
    a,b=code.syndrome(x,z);u,v=code.logical_masks(x,z)
    return a|(b<<len(code.sz))|(u<<(len(code.sx)+len(code.sz)))|(v<<(len(code.sx)+len(code.sz)+code.k))

def search(out):
    c=rank_exchange_css64();layers=base_layers(c)
    base=tuple(tuple(range(len(layers[i%2]))) for i in range(6))
    rng=Random(2026122810);records=[];best=None;baseline=None
    def trial(order,source,parent=None):
        nonlocal best,baseline
        ss,pp=make_schedule(c,layers,order);ev=event_signatures(ss)
        m=observation_game(ev,TRAIN,ss.counts)
        if baseline is None:baseline=m['loss'];counts=ss.counts
        elif ss.counts!=records[0]['counts']:raise AssertionError('unmatched location counts')
        ratio=[a/b for a,b in zip(m['loss'],baseline)]
        score=(max(ratio),sum(ratio)/len(ratio))
        if best is None or score<best[0]:best=(score,order,len(records))
        row={'source':source,'parent':parent,'orders':order,'counts':ss.counts,'score':score,'metrics':slim(m)}
        records.append(row)
        print(len(records),source,score,'best',best[0],flush=True)
    trial(base,'base')
    for i in range(32):
        order=tuple(tuple(rng.sample(list(range(len(layers[j%2]))),len(layers[j%2]))) for j in range(6))
        trial(order,'random')
    best_random=best[2]
    for i in range(64):
        parent=best[2];order=[list(x) for x in best[1]]
        a=rng.randrange(6);j,k=rng.sample(range(len(order[a])),2)
        order[a][j],order[a][k]=order[a][k],order[a][j]
        trial(tuple(map(tuple,order)),'local-swap',parent)
    rec={'schema':'axiom.r10.information-css-schedule/v1','seed':2026122810,'profiles':TRAIN,
         'design':records,'best_random':best_random,'selected':best[2],'baseline':0,
         'holdout_profiles':HOLD,'semantics':'Per-profile normalized first-order failure, common decoder weighted by equal conditional-event opponent; minimax profile score. Search only changes commuting layer order.'}
    out.write_text(json.dumps(rec,indent=2)+'\n')

def evaluate(path):
    rec=json.loads(path.read_text());c=rank_exchange_css64();layers=base_layers(c)
    arms={}
    for name,i in [('base',0),('random',rec['best_random']),('selected',rec['selected'])]:
        s,p=make_schedule(c,layers,rec['design'][i]['orders']);ev=event_signatures(s)
        train=observation_game(ev,TRAIN,s.counts);hold=observation_game(ev,HOLD,s.counts)
        # Keep the SAME train-selected correction table for holdout, never fit a new table.
        table=train['table'];correct={h:packed(c,*v) for h,v in table.items()}
        failures=[0.]*len(HOLD);without_pair=[0.]*len(HOLD)
        den=[sum(s.counts[k]*q[k]/(1-q[k]) for k in KINDS) for q in HOLD]
        failures_by_kind=defaultdict(lambda:[0,0])
        for e in ev:
            bad=e.joint!=correct.get(e.history,0)
            failures_by_kind[e.kind][0]+=int(bad);failures_by_kind[e.kind][1]+=1
            if bad:
                d=15 if e.kind=='cnot' else 3 if e.kind in ('idle','correlated_idle') else 1
                for j,q in enumerate(HOLD):failures[j]+=q[e.kind]/(1-q[e.kind])/d
        p0=[math.prod((1-q[k])**s.counts[k] for k in KINDS) for q in HOLD]
        hold_fixed={'conditional_failure':[a/b for a,b in zip(failures,den)],
                    'unconditional_lower':[a*b for a,b in zip(failures,p0)],
                    'unconditional_upper':[a*b+max(0.,1-b*(1+d)) for a,b,d in zip(failures,p0,den)],
                    'fault_mechanism_failures_by_kind':dict(failures_by_kind)}
        cert=s.ideal_certificate(p)
        rng=Random(2010);examples=rng.sample(ev,200)
        for e in examples:
            v=s.execute(faults={e.location:e.pauli})
            assert(v.history,v.x,v.z)==(e.history,e.x,e.z)
        arms[name]={'index':i,'ideal_certificate':cert,'counts':s.counts,'ticks':len(s.ticks),
                    'wires':s.max_wire,'holdout_fixed_decoder':hold_fixed,'train':slim(train),'raw_replay_single':len(examples)}
        print(name,hold_fixed,flush=True)
        arms[name]['pair_and_recovery']=pair_replay(s,ev,correct,table,c)
    rec['evaluation']=arms;path.write_text(json.dumps(rec,indent=2)+'\n')

def pair_replay(s,ev,correct,table,c):
    # Identical seeds, location types and event indices. Layout-specific
    # location IDs are mapped in forward schedule order for each kind.
    groups=defaultdict(lambda:defaultdict(list))
    for e in ev:groups[e.kind][e.location].append(e)
    groups={k:[sorted(es,key=lambda e:e.pauli) for _,es in sorted(g.items())] for k,g in groups.items()}
    keys=list(KINDS);cum=[sum(len(groups[k]) for k in keys[:i+1]) for i in range(len(keys))]
    receipt=[]
    for seed in (61401,61402):
        rng=Random(seed);bad=0;bad3=0;recovery=0;recovery3=0;checked=0;unknown=0
        for i in range(12000):
            # Two distinct uniformly drawn locations, independently uniform
            # within each event domain. No conditioning on success.
            sources=rng.sample(range(cum[-1]),2)
            events=[]
            for j in sources:
                k=next(k for k,end in zip(keys,cum) if j<end)
                idx=j-(cum[keys.index(k)-1] if keys.index(k)>0 else 0)
                es=groups[k][idx];events.append(es[rng.randrange(len(es))])
            h=events[0].history^events[1].history;x=events[0].x^events[1].x;z=events[0].z^events[1].z
            joint=events[0].joint^events[1].joint
            if i<64:
                r=s.execute(faults={e.location:e.pauli for e in events})
                assert(h,x,z)==(r.history,r.x,r.z);checked+=1
            rx,rz=table.get(h,(0,0));unknown+=int(h not in table)
            fail=joint!=correct.get(h,0);bad+=fail
            # Recovery noise applied to the actual physical correction mask.
            # Common pre-generated independent per-site draws across arms.
            rr=Random(seed*100000+i);nx=nz=0
            for q in range(c.n):
                if rr.random()<0.001:
                    a,b=rr.choice(((1,0),(0,1),(1,1)))
                    if (rx|rz)>>q&1:nx^=a<<q;nz^=b<<q
            recovery+=int(packed(c,x^rx^nx,z^rz^nz)!=0)
            # A third location in stress draw, kept distinct.
            j=rr.randrange(cum[-1])
            while j in sources:j=rr.randrange(cum[-1])
            k=next(k for k,end in zip(keys,cum) if j<end);idx=j-(cum[keys.index(k)-1] if keys.index(k)>0 else 0)
            es=groups[k][idx];third=es[rr.randrange(len(es))]
            h3=h^third.history;j3=joint^third.joint
            bad3+=int(j3!=correct.get(h3,0))
        receipt.append({'seed':seed,'two_faults':12000,'three_faults':12000,
            'strict_two_failures':bad,'strict_three_failures':bad3,'noisy_recovery_two_failures':recovery,
            'direct_physical_pair_checks':checked,'unknown_two_histories':unknown})
    # Explicit compact protected-state check, not just class lookup.
    rng=Random(12340);state=logical_probe_state(c.k);fidelities=[];strict=0
    for e in rng.sample(ev,64):
        actual=MultiCSSSector(c,state);r=s.execute(faults={e.location:e.pauli});actual.pauli(r.x,r.z)
        rx,rz=table.get(r.history,(0,0));_physical_pauli(actual,rx,rz,rng,0)
        expected=packed(c,r.x^rx,r.z^rz)==0
        if actual.syndrome()==(0,0):
            actual.canonicalize();f=float(abs(sum(a.conjugate()*b for a,b in zip(state,actual.state)))**2)
        else:f=0.0
        if expected:assert abs(f-1)<1e-11
        strict+=expected;fidelities.append(f)
    return {'panels':receipt,'compact_state_trials':64,'compact_state_strict_success':strict,'mean_fidelity':sum(fidelities)/64}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--evaluate-only',action='store_true');a=p.parse_args()
    if not a.evaluate_only:search(a.out)
    evaluate(a.out)
