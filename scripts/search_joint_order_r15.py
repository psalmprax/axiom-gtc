"""Joint X/Z spacetime schedule search without any extra CNOT."""
from pathlib import Path
from random import Random
import json,sys
from axiom_gtc.selective_cat_spacetime_qec import *
from axiom_gtc.streamed_information_qec import exact_one_bounds
from benchmark_information_css_schedule_r10 import TRAIN,HOLD
def main(root):
    root=Path(root);c=rank_exchange_css64();ns=52
    rng=Random(2026122815);rows=c.sz+c.sx;screen=[];orders=[]
    orders.append(tuple(range(ns)));orders.append(tuple(range(32,52))+tuple(range(32)))
    orders.append(tuple(sorted(range(ns),key=lambda j:(-rows[j].bit_count(),j))))
    for i in range(120):
        if i%3==0:o=tuple(rng.sample(range(ns),ns))
        elif i%3==1:
            z=rng.sample(range(32),32);x=rng.sample(range(32,52),20);o=tuple(v for pair in zip(z,x) for v in pair)+tuple(z[20:])
        else:
            o=tuple(sorted(range(ns),key=lambda j:(-rows[j].bit_count()+rng.uniform(-2,2),j)))
        orders.append(o)
    for i,o in enumerate(orders):
        s=joint_order_schedule(c,o,20,i);row={'index':i,'order':o,'seed':i,'ticks':len(s.ticks),'counts':s.counts}
        screen.append(row)
    screened=sorted(screen,key=lambda r:(r['ticks'],r['counts']['idle'],r['counts']['correlated_idle'],r['index']))
    best8=screened[:10];other=rng.sample(screened[10:],6)
    probes=candidate_probes(c,20,*R11_RECIPES[20][0]);baseline=temporal_base(c,fast_groups(c));e=event_signatures(baseline)
    ac,ta=select_probes(baseline,e,probes,TRAIN);ref=exact_one_bounds(baseline,e,probes,ac,ta,TRAIN,[1e-4]*4)
    evals=[]
    for row in best8+other:
        s=joint_order_schedule(c,row['order'],20,row['seed']);ev=event_signatures(s)
        a,t=select_probes(s,ev,probes,TRAIN);bounds=exact_one_bounds(s,ev,probes,a,t,TRAIN,[1e-4]*4)
        score=max(q['upper']/r['upper'] for q,r in zip(bounds,ref))
        e={'index':row['index'],'score':score,'ticks':row['ticks'],'train_bounds':bounds};evals.append(e)
        print(e['index'],e['ticks'],score,flush=True)
    best=min(evals,key=lambda r:(r['score'],r['ticks']));row=screen[best['index']]
    s=joint_order_schedule(c,row['order'],20,row['seed']);ev=event_signatures(s);a,t=select_probes(s,ev,probes,TRAIN)
    best['holdout']=exact_one_bounds(s,ev,probes,a,t,HOLD,[1e-4,1e-4,5e-4,1e-4])
    (root/'joint-search.json').write_text(json.dumps({'schema':'axiom.r15.joint-order-search/v1','screen':screen,'evaluated':evals,'selected':best['index'],
         'baseline_train':ref,'semantics':'All ideal pullbacks certified; same 703 data CNOTs, no ancilla compensation. Development score uses actual no/one-event bound.'},indent=2)+'\n')
    print('selected',best,row,flush=True)
if __name__=='__main__':main(sys.argv[1])
