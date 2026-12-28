"""Development-only search for temporal and selectively guarded extraction."""
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
import json,sys
from axiom_gtc.selective_cat_spacetime_qec import *
from axiom_gtc.streamed_information_qec import exact_one_bounds
from benchmark_heralded_cat_r14 import radius_sets
from benchmark_information_css_schedule_r10 import TRAIN,HOLD

def norm_groups(groups):return tuple((a,tuple(ids)) for a,ids in groups if ids)

def risk_checks(code,base,events):
    # Attribute actual dangerous ordinary CNOT mechanisms to their primary
    # stabilizer check; rank by weighted occurrence, not ideal final labels online.
    r1,r2=radius_sets(code);owner={};where={}
    for o in reversed(base._ops):
        if o.kind=='readout':owner[o.wires[0]]=o.obs
        elif o.kind=='prep':owner.pop(o.wires[0],None)
        elif o.kind=='cnot' and min(o.wires)<code.n:where[o.location]=owner[max(o.wires)]
    worst=Counter()
    for e in events:
        if e.kind=='cnot' and e.joint not in r1 and e.location in where:worst[where[e.location]]+=1
    return worst

def select_late(code,events,axis,budget):
    ns=len(code.sz);ids=range(ns) if axis=='Z' else range(len(code.sx));offset=0 if axis=='Z' else ns
    # Late Z checks observe X-hook terminal syndrome and vice versa.
    r1,_=radius_sets(code);counts=Counter()
    for e in events:
        if e.kind!='cnot' or e.joint in r1:continue
        syn=(e.joint>>offset)&((1<<len(ids))-1)
        if syn:counts[syn]+=1
    chosen=[]
    for _ in range(budget):
        j=max((j for j in ids if j not in chosen),key=lambda j:(sum(v for s,v in counts.items() if s>>j&1),-j))
        chosen.append(j);counts=Counter({s:v for s,v in counts.items() if not(s>>j&1)})
    return tuple(sorted(chosen))

def main(root):
    root=Path(root);c=rank_exchange_css64();z=tuple(range(len(c.sz)));x=tuple(range(len(c.sx)))
    baseline=temporal_base(c,fast_groups(c));es=event_signatures(baseline);worst=risk_checks(c,baseline,es)
    candidates=[('baseline',fast_groups(c),None,9,(7,16)),('reverse',fast_groups(c,'XZ'),None,9,(7,16))]
    for a,rows,other,others in [('Z',z,'X',x),('X',x,'Z',z)]:
        for n in (4,8,12,16):
            if n>=len(rows):continue
            late=select_late(c,es,a,n);early=tuple(j for j in rows if j not in late)
            candidates.append((a+'-tail-'+str(n),((a,early),(other,others),(a,late)),None,9,(7,16)))
    zl=select_late(c,es,'Z',8);xl=select_late(c,es,'X',5)
    candidates.append(('four-blocks',(('Z',tuple(j for j in z if j not in zl)),('X',tuple(j for j in x if j not in xl)),('Z',zl),('X',xl)),None,9,(7,16)))
    for i,_ in worst.most_common(3):
        a='Z' if i<len(z) else 'X';j=i if a=='Z' else i-len(z)
        for seg in (3,9):
            candidates.append((f'guard-{a}{j}-k{seg}',fast_groups(c),(a,j),seg,(7,16)))
    rows=[];probes=candidate_probes(c,20,*R11_RECIPES[20][0]);r1,r2=radius_sets(c)
    def score(name,g,cat,k,seeds):
        g=norm_groups(g)
        if cat is None:s=temporal_base(c,g,20,seeds);ev=event_signatures(s);nr=0
        else:s=SelectiveCatBase(c,g,selected=cat,segments=k,seeds=seeds);ev,nr=s.effective_events()
        ac,ta=select_probes(s,ev,probes,TRAIN);bounds=exact_one_bounds(s,ev,probes,ac,ta,TRAIN,[1e-4]*4)
        counts=Counter()
        for e in ev:
            if e.kind!='correlated_idle':counts['ordinary']+=1;counts['outside_r1']+=e.joint not in r1;counts['outside_r2']+=e.joint not in r2
        row={'name':name,'groups':g,'selected_cat':cat,'segments':k,'seeds':seeds,'ticks':len(s.ticks),'counts':s.counts,
             'ordinary':dict(counts),'rejected_mechanisms':nr,'candidate_train_upper':[v['upper'] for v in bounds],
             'conditional_actions':dict(Counter(ac.values()))}
        rows.append(row);print(name,len(s.ticks),row['candidate_train_upper'],row['ordinary'],flush=True)
    for args in candidates:score(*args)
    base=rows[0]['candidate_train_upper']
    for row in rows:row['score']=max(v/b for v,b in zip(row['candidate_train_upper'],base))
    best=min((i for i,r in enumerate(rows) if r['selected_cat'] is None),key=lambda i:(rows[i]['score'],rows[i]['ticks']))
    # Search matched layer-order seeds around the best temporal partition.
    r=rows[best]
    for seeds in ((1,4),(3,9),(11,19),(23,29)):
        score(r['name']+'-seeds-'+str(seeds),r['groups'],None,9,seeds)
    for row in rows:row['score']=max(v/b for v,b in zip(row['candidate_train_upper'],base))
    best=min((i for i,r in enumerate(rows) if r['selected_cat'] is None),key=lambda i:(rows[i]['score'],rows[i]['ticks']))
    guarded=min((i for i,r in enumerate(rows) if r['selected_cat'] is not None and r['segments']==9),key=lambda i:(rows[i]['score'],rows[i]['ticks']))
    # Exact bounds for fixed temporal paths. For dynamic cat rejection the
    # nominal probability model is only a development score; noisy replay
    # is the admission test.
    for i in {0,best,guarded}:
        r=rows[i];m,ev,_=build_selective_model(norm_groups(r['groups']),selected=None if r['selected_cat'] is None else tuple(r['selected_cat']),segments=r['segments'],seeds=tuple(r['seeds']))
        r['holdout_nominal_one_event_bounds']=exact_one_bounds(m.base,ev,m.probes,m.actions,m.decoder.one_table,HOLD,[1e-4,1e-4,5e-4,1e-4])
    (root/'search.json').write_text(json.dumps({'schema':'axiom.r15.selective-search/v1','development_profiles':TRAIN,'holdout_profiles':HOLD,
        'designs':rows,'selected_temporal':best,'selected_guarded':guarded,'dangerous_check_counts':dict(worst),
        'semantics':'Temporal paths exact no/one-event bounds; dynamic cat retry uses nominal survival ranking only, not a rigorous full retry probability bound.'},indent=2)+'\n')
    print('selected',best,guarded,rows[best]['name'],rows[guarded]['name'],flush=True)
if __name__=='__main__':main(sys.argv[1])
