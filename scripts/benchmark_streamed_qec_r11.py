"""Frozen-controls design search for width-limited information-directed QEC."""
import argparse,json,hashlib,time
from pathlib import Path
from collections import Counter
from axiom_gtc.streamed_information_qec import *
from axiom_gtc.information_css_schedule import rank_exchange_information_circuit
from axiom_gtc.noisy_flagged_css import AdaptiveFlagCircuit
from benchmark_information_css_schedule_r10 import TRAIN,HOLD

RECOVERY=[1e-4,1e-4,5e-4,1e-4]

def choose_seed(code,width,axis):
    rows=code.sz if axis=='Z' else code.sx
    data=[]
    for seed in range(24):
        s,p=streamed_schedule(code,[(axis,tuple(range(len(rows))),seed)],width)
        data.append((len(s.ticks),s.counts['idle'],s.counts['correlated_idle'],seed))
    return min(data)[3],data

def build(code,width,rounds,seeds,singles=True):
    zs=tuple(range(len(code.sz)));xs=tuple(range(len(code.sx)))
    groups=[g for _ in range(rounds) for g in [('Z',zs,seeds[0]),('X',xs,seeds[1])]]
    base,p=streamed_schedule(code,groups,width);cert=base.ideal_certificate(p)
    probes=candidate_probes(code,width,*seeds,singles=singles);es=event_signatures(base)
    actions,table=select_probes(base,es,probes,TRAIN)
    return base,es,probes,actions,table,cert

def search(path,prior_path):
    c=rank_exchange_css64();d=json.loads(prior_path.read_text());prior=AdaptiveFlagCircuit(d)
    assert c==prior.code
    f=Probe(prior.follow,tuple(range(52)));tr={h:'ZX' for h in prior.trigger}
    old={(h&((1<<prior.base_bits)-1),h>>prior.base_bits):v for h,v in prior._corrections.items()}
    pe=event_signatures(prior.base);pb=exact_one_bounds(prior.base,pe,{'ZX':f},tr,old,HOLD,RECOVERY)
    r10=rank_exchange_information_circuit(pair_fallback=False)
    r10p={a:Probe(s,tuple(range(32)) if a=='Z' else tuple(range(32,52)) if a=='X' else tuple(range(52))) for a,s in r10.probes.items()}
    r10b=exact_one_bounds(r10.base,event_signatures(r10.base),r10p,r10.actions,r10.table,HOLD,RECOVERY)
    rec={'schema':'axiom.r11.streamed-search/v1','prior_path_sha256':hashlib.sha256(prior_path.read_bytes()).hexdigest(),
         'prior_normalized_sha256':prior.schedule_sha256,'prior_resources':{'width':prior.base.max_wire,'base_ticks':len(prior.base.ticks),'base_counts':prior.base.counts,'follow_ticks':len(prior.follow.ticks),'follow_counts':prior.follow.counts},
         'prior_bounds_frozen_decoder':pb,'r10_bounds_frozen_decoder':r10b,'train_profiles':TRAIN,'holdout_profiles':HOLD,
         'design':[],'seed_search':[]}
    print('prior',pb,'R10',r10b,flush=True)
    for width in (9,13,17,20,24):
        z,zd=choose_seed(c,width,'Z');x,xd=choose_seed(c,width,'X');seeds=(z,x)
        rec['seed_search'].append({'width':width,'Z':zd,'X':xd,'selected':seeds})
        for rounds in (1,2):
            b,es,ps,ac,ta,ce=build(c,width,rounds,seeds)
            # Width and round selection only on training noise; never holdout.
            train=exact_one_bounds(b,es,ps,ac,ta,TRAIN,[1e-4]*4)
            row={'width':width,'rounds':rounds,'seeds':seeds,'base_counts':b.counts,'ticks':len(b.ticks),'certificate':ce,
                 'actions':dict(Counter(ac.values())),'train':train}
            rec['design'].append(row)
            print('candidate',width,rounds,len(b.ticks),[round(v['upper'],7) for v in train],Counter(ac.values()).most_common(5),flush=True)
    # Choose best width<=17 by maximum normalized development upper relative
    # to R10 development upper. Compare both one and two round choices.
    r10train=exact_one_bounds(r10.base,event_signatures(r10.base),r10p,r10.actions,r10.table,TRAIN,[1e-4]*4)
    for row in rec['design']:
        row['score']=max(v['upper']/ref['upper'] for v,ref in zip(row['train'],r10train))
    eligible=[i for i,row in enumerate(rec['design']) if row['width']<=17]
    best=min(eligible,key=lambda i:(rec['design'][i]['score'],rec['design'][i]['ticks']))
    best1=min((i for i in eligible if rec['design'][i]['rounds']==1),key=lambda i:rec['design'][i]['score'])
    rec['selected']=best;rec['selected_one_round']=best1
    for i in sorted({best,best1}):
        row=rec['design'][i];b,es,ps,ac,ta,_=build(c,row['width'],row['rounds'],row['seeds'])
        row['holdout']=exact_one_bounds(b,es,ps,ac,ta,HOLD,RECOVERY)
    path.write_text(json.dumps(rec,indent=2)+'\n')
    print('selected',best,best1,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('prior',type=Path);a=p.parse_args();search(a.out,a.prior)
