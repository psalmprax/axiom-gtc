"""Matched physical noisy base-round comparison, no hidden terminal oracle.

Fast forward uses precomputed exact linear Pauli signatures within each
nominal batch; verification branches are physically replayed before retry.
"""
from pathlib import Path
import json,argparse,time
from collections import Counter
from random import Random
from axiom_gtc.heralded_cat_qec import *
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.spacetime_information_qec import rank_exchange_spacetime_circuit
from compare_streamed_qec_r11 import Sampler
from benchmark_heralded_cat_r14 import radius_sets,data_response,train_containment_decoder
from benchmark_information_css_schedule_r10 import HOLD

PROFILES=[{'cnot':1e-7,'prep':1e-7,'readout':1e-7,'idle':1e-7,'correlated_idle':1e-7},HOLD[0]]

def build_cat(k):
    c=rank_exchange_css64();batches=make_batches(c,k);offsets=[];v=0;samplers=[]
    for b in batches:offsets.append(v);v+=b.accepted.obs_limit;samplers.append(Sampler(b.accepted))
    events=[]
    for i,(b,s) in enumerate(zip(batches,samplers)):
        cache={}
        for e in s.events:
            if e.history&b.verification_mask:
                # Proven by exhaustive rejection replay in the singleton audit.
                h=((e.history&b.verification_mask)<<offsets[i])|(1<<(v+i));j=x=z=0
            else:
                x,z=e.x,e.z;j=e.joint;key=x,z
                if key not in cache:cache[key]=sum(data_response(c,t,x,z)<<offsets[j] for j,t in enumerate(batches) if j>i)
                h=(e.history<<offsets[i])|cache[key]
            events.append((h,j,x,z,e.kind))
        print('training batch',k,i+1,len(batches),flush=True)
    table,plain,miss=train_containment_decoder(c,events,radius=1 if k==17 else 2)
    return c,batches,samplers,offsets,v,table,miss

def actual_batch(b,s,x,z,p,rng,verify=False):
    h,dx,dz,faults=s.draw(rng,p,True);h^=data_response(s.s.code,b,x,z)
    if h&b.verification_mask:
        # Draw independent physical suffix for the rejected/discarded cat,
        # preserving exactly the accepted-schedule prefix mechanisms.
        prefix={o.location for t in b.rejected.ticks[:b.prefix_ticks] for o in t}
        rf={loc:e for loc,e in b.rejected.draw_faults(rng,p).items() if loc not in prefix}
        r=execute_batch(b,x,z,faults=faults,reject_suffix=rf)
        assert r.rejected and r.history==(h&b.verification_mask)
        return r,len(faults),len(rf)
    if verify:
        r=execute_batch(b,x,z,faults=faults);assert(r.history,r.x,r.z,r.rejected)==(h,x^dx,z^dz,False)
    return BatchResult(h,x^dx,z^dz,False,len(b.accepted.ticks),b.accepted.counts['cnot']),len(faults),0

def main(root,arm,trials):
    c=rank_exchange_css64();r1,r2=radius_sets(c)
    if arm=='r13':
        m=rank_exchange_spacetime_circuit().model;s=m.base;sampler=Sampler(s)
        table,_,miss=train_containment_decoder(c,[(e.history,e.joint,e.x,e.z,e.kind) for e in sampler.events],radius=1)
    else:c,batches,samplers,offsets,v,table,miss=build_cat(int(arm))
    print('table size',arm,len(table),'infeasible',miss,flush=True)
    out={'schema':'axiom.r14.noisy-base-round/v1','arm':arm,'profiles':PROFILES,'recovery_rates':[1e-6,1e-4],'table_histories':len(table),'infeasible':miss,'panels':[]}
    for idx,p in enumerate(PROFILES):
        master=Random(712990+idx);cnt=Counter()
        for shot in range(trials):
            rng=Random(master.getrandbits(64));x=z=h=0;aborted=False
            if arm=='r13':
                h,x,z,ff=sampler.draw(rng,p,True);ticks=len(s.ticks);cnots=s.counts['cnot']
                if shot<16:
                    r=s.execute(faults=ff);assert(r.history,r.x,r.z)==(h,x,z)
                cnt['faults']+=len(ff)
            else:
                ticks=cnots=0
                for i,(b,ss) in enumerate(zip(batches,samplers)):
                    r,n,extra=actual_batch(b,ss,x,z,p,rng,verify=shot<16);cnt['potential_accepted_faults']+=n;cnt['reject_suffix_faults']+=extra
                    x,z=r.x,r.z;ticks+=r.ticks;cnots+=r.cnots
                    if r.rejected:
                        cnt['retries']+=1;h|=1<<(v+i);first_flags=r.history
                        r,n,extra=actual_batch(b,ss,x,z,p,rng,verify=shot<16);cnt['potential_accepted_faults']+=n;cnt['reject_suffix_faults']+=extra
                        x,z=r.x,r.z;ticks+=r.ticks;cnots+=r.cnots
                        if r.rejected:aborted=True;h|=first_flags<<offsets[i];break
                        h|=first_flags<<offsets[i]
                    h|=r.history<<offsets[i]
            raw=quotient(c,x,z);cnt['raw_outside_radius1']+=raw not in r1;cnt['raw_outside_radius2']+=raw not in r2
            rx,rz=table.get(h,(0,0)) if not aborted else (0,0);cnt['unknown']+=h not in table;cnt['aborted']+=aborted
            x^=rx;z^=rz
            recovery=1e-6 if idx==0 else 1e-4
            rr=Random(rng.getrandbits(64))
            for q in range(c.n):
                if (rx|rz)>>q&1 and rr.random()<recovery:
                    xx,zz=rr.choice(((1,0),(0,1),(1,1)));x^=xx<<q;z^=zz<<q
            j=quotient(c,x,z);cnt['strict_failure']+=bool(j or aborted);cnt['outside_radius1']+=j not in r1 or aborted;cnt['outside_radius2']+=j not in r2 or aborted
            if c.syndrome(x,z)==(0,0):cnt['zero_syndrome_logical_failure']+=c.logical_masks(x,z)!=(0,0)
            cnt.update(ticks=ticks,cnot=cnots,recovery_gates=(rx|rz).bit_count())
        row={'profile_index':idx,'trials':trials,'seed':712990+idx,'metrics':dict(cnt),'direct_replay_trials':16};out['panels'].append(row)
        print(arm,row,flush=True);root.joinpath(arm+'-noise.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('arm');p.add_argument('--trials',type=int,default=2400);a=p.parse_args();main(a.out,a.arm,a.trials)
