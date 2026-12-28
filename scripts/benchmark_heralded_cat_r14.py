"""Exact single-fault containment audit and observed-only recovery design."""
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
import json,sys,time,argparse
from axiom_gtc.heralded_cat_qec import *
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.spacetime_information_qec import rank_exchange_spacetime_circuit
from axiom_gtc.information_css_schedule import event_signatures,domain_size,R10_TRAIN_PROFILES
from axiom_gtc.noisy_css_trajectory import _physical_pauli,logical_probe_state
from axiom_gtc.multi_css_sector import MultiCSSSector


def radius_sets(code):
    one=[(q,quotient(code,x,z)) for q in range(code.n) for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]]
    r1={0,*[j for _,j in one]};r2=set(r1)
    for i,(q,j) in enumerate(one):
        for t,k in one[i+1:]:
            if q!=t:r2.add(j^k)
    return r1,r2


def data_response(code,batch,x,z):
    # The ideal physical readout of each primary stabilizer, with all
    # verification and auxiliary outcomes zero.
    return sum(((x&zrow).bit_count()+(z&xrow).bit_count())%2<<i for i,(xrow,zrow) in enumerate(batch.primary))


def audit_cat(code,k,verified=True,width=20):
    batches=make_batches(code,k,width,verified=verified);off=[];v=0
    for b in batches:off.append(v);v+=b.accepted.obs_limit
    r1,r2=radius_sets(code);events=[];counts=Counter();resources=Counter();raw=Counter();direct=0;reject_direct=0
    # Composition: verify physical propagation of input Pauli basis
    # through every accepted batch, including independent observed bits.
    for i,b in enumerate(batches):
        for q in range(code.n):
            for x,z in [(1<<q,0),(0,1<<q)]:
                rr=b.accepted.execute(x,z);assert(rr.history,rr.x,rr.z)==(data_response(code,b,x,z),x,z)
        resources.update(ticks=len(b.accepted.ticks),**b.accepted.counts)
        es=event_signatures(b.accepted)
        for e in Random(123+i).sample(es,min(len(es),16)):
            r=b.accepted.execute(faults={e.location:e.pauli})
            assert(r.history,r.x,r.z)==(e.history,e.x,e.z);direct+=1
        # Later ideal readout is computed only to generate the training
        # history, never supplied to a runtime decoder.
        response_cache={}
        for e in es:
            counts[e.kind]+=1
            if e.history&b.verification_mask:
                # The actual prefix flag halts data interaction. Every
                # rejected ordinary single event is directly replayed.
                r=execute_batch(b,faults={e.location:e.pauli})
                assert r.rejected;reject_direct+=1
                x,z=r.x,r.z;raw['rejected']+=1
                # A sole verification-rejection event must not touch data.
                assert(x,z)==(0,0)
                h=(r.history<<off[i])|(1<<(v+i))
            else:
                x,z=e.x,e.z;h=e.history<<off[i]
                key=x,z
                if key not in response_cache:
                    response_cache[key]=sum(data_response(code,t,x,z)<<off[j] for j,t in enumerate(batches) if j>i)
                h|=response_cache[key]
            j=quotient(code,x,z);ordinary=e.kind!='correlated_idle'
            raw['mechanisms']+=1;raw['ordinary']+=ordinary;raw['outside_radius1']+=j not in r1;raw['outside_radius2']+=j not in r2
            raw['ordinary_outside_radius1']+=ordinary and j not in r1
            raw['ordinary_outside_radius2']+=ordinary and j not in r2
            raw['correlated_outside_radius2']+=not ordinary and j not in r2
            events.append((h,j,x,z,e.kind))
        print('batch',k,i+1,len(batches),'mechanisms',raw['mechanisms'],'ordinary outside r1',raw['ordinary_outside_radius1'],flush=True)
    stats={'segments':k,'verified':verified,'batches':len(batches),'width':code.n+width,'resources':dict(resources),
           'raw':dict(raw),'event_counts':dict(counts),'all_basis_input_replays':len(batches)*128,
           'direct_single_replays':direct,'direct_rejection_replays':reject_direct,
           'verification_plans':{str(k):{'parities':verification_masks(k)[0],'dangerous_patterns':verification_masks(k)[1]}
                                 for k in sorted({min(k,r.bit_count()) for r in code.sx+code.sz})}}
    return batches,events,stats,resources


def audit_baseline(code):
    m=rank_exchange_spacetime_circuit().model;s=m.base;es=event_signatures(s)
    r1,r2=radius_sets(code);raw=Counter()
    for e in es:
        j=e.joint;ordinary=e.kind!='correlated_idle';raw['mechanisms']+=1;raw['ordinary']+=ordinary
        raw['outside_radius1']+=j not in r1;raw['outside_radius2']+=j not in r2
        raw['ordinary_outside_radius1']+=ordinary and j not in r1
        raw['ordinary_outside_radius2']+=ordinary and j not in r2
        raw['correlated_outside_radius2']+=not ordinary and j not in r2
    for e in Random(168).sample(es,256):
        r=s.execute(faults={e.location:e.pauli});assert(r.history,r.x,r.z)==(e.history,e.x,e.z)
    return s,[(e.history,e.joint,e.x,e.z,e.kind) for e in es],{'width':s.max_wire,'resources':{'ticks':len(s.ticks),**s.counts},'raw':dict(raw),'direct_single_replays':256}


def train_containment_decoder(code,events,radius=1):
    """Select a posterior-weighted correction only within a certified
    residual-radius constraint for ALL ordinary singleton alternatives.
    Correlated idle-pair events are separately constrained to radius two.
    """
    r1,r2=radius_sets(code);ordinary_radius=r1 if radius==1 else r2
    cells=defaultdict(lambda:defaultdict(Counter));reps={(0,0):(0,0)};ordinary=defaultdict(set);correlated=defaultdict(set)
    for h,j,x,z,k in events:
        cells[h][j][k]+=1
        (ordinary if k!='correlated_idle' else correlated)[h].add(j)
        old=reps.get((h,j))
        if old is None or ((x|z).bit_count(),x,z)<((old[0]|old[1]).bit_count(),*old):reps[h,j]=(x,z)
    cells[0][0];table={};plain={};infeasible=0
    ws={k:sum(p[k]/(1-p[k])/domain_size(k) for p in R10_TRAIN_PROFILES) for k in ('cnot','prep','readout','idle','correlated_idle')}
    for h,classes in cells.items():
        mass={j:sum(v*ws[k] for k,v in ks.items()) for j,ks in classes.items()}
        best=0 if h==0 else max(mass,key=lambda j:(mass[j],-j));plain[h]=reps[h,best]
        if h==0:
            table[h]=(0,0)
            if not all(j in ordinary_radius for j in ordinary[h]) or not all(j in r2 for j in correlated[h]):infeasible+=1
            continue
        def admissible(j):return all(j^v in ordinary_radius for v in ordinary[h]) and all(j^v in r2 for v in correlated[h])
        options=[j for j in set(classes)|{0} if admissible(j)]
        if not options:infeasible+=1;table[h]=plain[h]
        else:
            best=max(options,key=lambda j:(mass.get(j,0),-j));table[h]=(0,0) if not best else reps[h,best]
    return table,plain,infeasible


def decoder_metrics(code,events,table):
    r1,r2=radius_sets(code);classes={h:quotient(code,*v) for h,v in table.items()};out=Counter();bykind=defaultdict(Counter)
    for h,j,x,z,k in events:
        v=j^classes.get(h,0);ordinary=k!='correlated_idle';out['strict_failure']+=v!=0
        out['ordinary_outside_radius1']+=ordinary and v not in r1;out['ordinary_outside_radius2']+=ordinary and v not in r2
        out['correlated_outside_radius2']+=not ordinary and v not in r2
        bykind[k]['mechanisms']+=1;bykind[k]['strict_failure']+=v!=0;bykind[k]['outside_radius1']+=v not in r1;bykind[k]['outside_radius2']+=v not in r2
    return {'counts':dict(out),'by_kind':{k:dict(v) for k,v in bykind.items()}}


def main(root,arm):
    c=rank_exchange_css64()
    if arm=='r13':
        s,es,receipt=audit_baseline(c)
    else:
        verified='unverified' not in arm;k=int(arm.split('-')[0]);width=int(arm.split('-w')[-1]) if '-w' in arm else 20;b,es,receipt,resources=audit_cat(c,k,verified,width)
    print('raw',arm,receipt['raw'],flush=True)
    table,plain,miss=train_containment_decoder(c,es,radius=1)
    receipt['radius1_constrained']=decoder_metrics(c,es,table);receipt['radius1_constraint_infeasible_histories']=miss
    receipt['unconstrained']=decoder_metrics(c,es,plain)
    if arm.startswith(('8-','9-')):
        t2,_,miss2=train_containment_decoder(c,es,radius=2)
        receipt['radius2_constrained']=decoder_metrics(c,es,t2);receipt['radius2_constraint_infeasible_histories']=miss2
    if arm!='r13' and int(arm.split('-')[0])==17 and not arm.endswith('unverified'):
        # Exact restoration/containment certificate over the complete
        # modeled single-fault subchannel, including rejected preparation.
        assert receipt['raw']['ordinary_outside_radius1']==0
        assert receipt['raw']['correlated_outside_radius2']==0
        assert miss==0
        assert receipt['radius1_constrained']['counts']['ordinary_outside_radius1']==0
        assert receipt['radius1_constrained']['counts']['correlated_outside_radius2']==0
    root.joinpath(arm+'.json').write_text(json.dumps({'schema':'axiom.r14.heralded-cat-singleton/v1','arm':arm,**receipt},indent=2)+'\n')
    print('done',arm,receipt['radius1_constraint_infeasible_histories'],receipt['radius1_constrained']['counts'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('arm');a=p.parse_args();main(a.out,a.arm)
