"""Fresh proof portfolio and exact hypergraph settlement/compact certificates.

A second panel is sealed, alpha-disjoint from the first and all supplied
historical roots, before validation-only routing selection. The new
shortcut charges explicit proof-constructor work and uses independent
verification; no labels or certificates enter the solver.
"""
import argparse,functools,gzip,json,random,statistics,time
from pathlib import Path
import numpy as np
import torch
import stem_phase_geometry_r7 as r
import stem_phase_geometry_listwise_r7 as lw
from axiom_gtc.proof_obligation_geometry import (obligation_chart,obligation_chart_dijkstra,
    candidate_geometry,candidate_geometry_dijkstra,share_proof,proof_size)

def rows_from(path):
    return [{**x,'formula':r.ind.tuple_tree(x['formula'])} for x in json.loads(gzip.decompress(path.read_bytes()))]

def load_model(mode,seed,base,listwise=False):
    m=(lw.ListRanker(mode) if listwise else r.Ranker(mode))
    p=base/f'{mode}-{seed}.npz'
    with np.load(p,allow_pickle=False) as a:m.load_state_dict({k:torch.from_numpy(a[k].copy()) for k in a.files})
    m.eval();return m

def route(goal,cap,kind,phase_factory,classical_factory):
    if cap<=0:return None,0
    if kind=='symbolic':return r.ind.symbolic_search(goal,cap)
    if kind=='structural':return r.c.rollout((),goal,cap,r.c.heuristic)
    if kind=='geometry':return r.c.rollout((),goal,cap,r.geometry_order)
    if kind in ('phase','classical'):
        rank,_=(phase_factory if kind=='phase' else classical_factory)()
        return r.c.rollout((),goal,cap,rank)
    if kind in ('compact-phase','compact-classical','compact-geometry','tree-phase'):
        if kind=='compact-geometry':rank=r.geometry_order
        else:rank,_=(classical_factory if kind=='compact-classical' else phase_factory)()
        return r.budgeted_rollout(goal,cap,rank,True,compact=kind!='tree-phase')
    raise ValueError(kind)

def evaluate(rows,cap,policy,phase_factory,classical_factory,engine='dijkstra',proofs=None):
    original=(r.obligation_chart,r.candidate_geometry)
    r.obligation_chart,r.candidate_geometry=(obligation_chart_dijkstra,candidate_geometry_dijkstra) if engine=='dijkstra' else (obligation_chart,candidate_geometry)
    # Cache policy is identical and reset on each complete panel. No proof
    # or label memoization persists between alternatives or candidate arms.
    obligation_chart.cache_clear();obligation_chart_dijkstra.cache_clear();r.features.cache_clear()
    old={k:getattr(r.c,k) for k in ('closure','size','depth','atoms','facts')}
    for k,v in old.items():setattr(r.c,k,functools.lru_cache(maxsize=32768)(v))
    start=time.perf_counter();results=[]
    try:
        for x in rows:
            goal=x['formula'];p=None;nodes=0;begin=time.perf_counter()
            for kind,fraction in policy:
                amount=cap-nodes if fraction is None else min(cap-nodes,max(1,int(cap*fraction)))
                if amount<=0:break
                p,n=route(goal,amount,kind,phase_factory,classical_factory);nodes+=n
                if p is not None:break
            assert nodes<=cap
            if p is not None:
                assert x['expected'] and r.ind.check_proof(goal,p)
                if proofs is not None:proofs.append((goal,p))
            results.append(dict(id=x['id'],family=x['family'],expected=x['expected'],proved=p is not None,
                nodes=nodes,proof_size=proof_size(p) if p is not None else None,hash=r.digest(p) if p is not None else None,
                seconds=time.perf_counter()-begin))
    finally:
        r.obligation_chart,r.candidate_geometry=original
        for k,v in old.items():setattr(r.c,k,v)
    return dict(proved=sum(x['proved'] for x in results),positive_nodes=sum(x['nodes'] for x in results if x['expected']),
        total_nodes=sum(x['nodes'] for x in results),seconds=time.perf_counter()-start,rows=results)

def geometry_replay(rows,phase_factory,classical_factory):
    # Plain ranker path excludes certificate tie differences. Compare all
    # exact proof/search traces, then paired timing on identical panel.
    runs={'fixedpoint':[],'dijkstra':[]}
    policy=(('phase',None),)
    rng=random.Random(920617)
    for rep in range(5):
        keys=list(runs);rng.shuffle(keys)
        for k in keys:runs[k].append(evaluate(rows,32,policy,phase_factory,classical_factory,k))
    baseline=[(x['id'],x['proved'],x['nodes'],x['hash']) for x in runs['fixedpoint'][0]['rows']]
    for group in runs.values():
        for z in group:assert [(x['id'],x['proved'],x['nodes'],x['hash']) for x in z['rows']]==baseline
    med={k:statistics.median(v['seconds'] for v in group) for k,group in runs.items()}
    return dict(scope='identical plain phase search and proof hashes',panel=len(rows),median_seconds=med,
        speedup=med['fixedpoint']/med['dijkstra'],runs={k:[v['seconds'] for v in group] for k,group in runs.items()},
        proved=runs['dijkstra'][0]['proved'],nodes=runs['dijkstra'][0]['positive_nodes'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--pairwise',required=True,type=Path);p.add_argument('--listwise',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    pair=json.loads((a.pairwise/'research-receipt.json').read_text())
    li=json.loads((a.listwise/'research-receipt.json').read_text())
    # Choose the ranking model separately within each family, only by
    # validation top-action regret when available. Listwise is a new fixed
    # method; no first-panel test scores select seed/architecture.
    phase=load_model(*li['selected']['phase'],a.listwise,listwise=True)
    classical=load_model(*li['selected']['classical'],a.listwise,listwise=True)
    pf=lambda:lw.rank_factory(phase,True);cf=lambda:lw.rank_factory(classical,True)
    prior=rows_from(a.pairwise/'sealed-panel.json.gz')
    prior_keys,counts=r.all_known(r.t.dataset())
    prior_keys.update(r.c.canonical_state((),x['formula']) for x in r.ind.load_panel())
    # Exclude every generated training/validation witness root, including
    # unused augmentation, and all first-panel roots.
    aug,known=r.certified_family_panel(r.stress.templates,prior_keys,729201,15,max_tokens=72)
    va,known=r.certified_family_panel(r.stress.templates,known,729202,5,max_tokens=72)
    # Also recover exactly the earlier augmentation stream (before
    # independent-panel audit) to exclude all actual training roots.
    old_known,_=r.all_known(r.t.dataset())
    old_aug,old_known=r.certified_family_panel(r.stress.templates,old_known,729201,15,max_tokens=72)
    old_va,old_known=r.certified_family_panel(r.stress.templates,old_known,729202,5,max_tokens=72)
    known.update(old_known);known.update(r.c.canonical_state((),x['formula']) for x in prior)
    fresh,known=r.certified_family_panel(r.new_templates,known,729401,6)
    neg,known=r.negatives(known,729402,12);fresh+=neg;random.Random(729403).shuffle(fresh)
    for x in fresh:
        assert r.ind.check_proof(x['formula'],x['certificate']) if x['expected'] else r.ind.verify_model(x['formula'],x['countermodel'])
    panel=a.out/'sealed-second-panel.json.gz';panel.write_bytes(gzip.compress(json.dumps(fresh,separators=(',',':')).encode(),mtime=0))
    dev=old_va+[x for x in r.ind.unseen_panel() if not x['expected']]
    # Policy selection exclusively on development data, never fresh labels.
    candidates={'symbolic':(('symbolic',None),),'compact-phase':(('compact-phase',None),),
        'compact-classical':(('compact-classical',None),),'compact-geometry':(('compact-geometry',None),)}
    for frac in (.125,.25,.5,.75):
        for kind in ('compact-phase','compact-classical','compact-geometry'):
            candidates[f'symbolic-{frac}-{kind}']=(('symbolic',frac),(kind,None))
    devout={}
    for name,p in candidates.items():
        z=evaluate(dev,128,p,pf,cf);devout[name]={k:v for k,v in z.items() if k!='rows'}
    # Lexicographic objective: maximize certified proofs, then minimize
    # measured wall time. Time is exploratory on one CPU.
    selected=min(devout,key=lambda k:(-devout[k]['proved'],devout[k]['seconds']))
    policies={'symbolic':candidates['symbolic'],'structural':(('structural',None),),
        'geometry':(('geometry',None),),'phase':(('phase',None),),'classical':(('classical',None),),
        'tree-phase':(('tree-phase',None),),'compact-phase':candidates['compact-phase'],
        'compact-classical':candidates['compact-classical'],'compact-geometry':candidates['compact-geometry'],
        'validation-selected-portfolio':candidates[selected]}
    result=dict(scope='Second independently certified root-disjoint panel; validation-selected budgeted portfolio; compact witnesses independently checked',
        panel_sha256=r.sha(panel),known_alpha_roots=len(known)-len(fresh),positive=sum(x['expected'] for x in fresh),
        negative=len(neg),selected_models=li['selected'],development=devout,selected=selected,
        selected_policy=candidates[selected],geometry_replay=geometry_replay(fresh,pf,cf),results={})
    print('PORTFOLIO',selected,result['geometry_replay'],flush=True)
    proofs={'independent_witnesses':{'heldout':[(x['formula'],x['certificate']) for x in fresh if x['expected']]}}
    for cap in (16,32,64,128):
        result['results'][str(cap)]={}
        for name,policy in policies.items():
            terms=[];z=evaluate(fresh,cap,policy,pf,cf,proofs=terms if cap==128 else None)
            result['results'][str(cap)][name]=z
            if cap==128:proofs[name]={'heldout':terms}
            print(cap,name,z['proved'],z['positive_nodes'],round(z['seconds'],4),flush=True)
    ref=[]
    for row in neg:
        w,n=r.integrated.countermodel(row['formula']);assert w is not None and r.ind.verify_model(row['formula'],w)
        ref.append(dict(id=row['id'],tested=n,countermodel=w))
    result['independent_refutations']=ref
    result['lean_exported']=r.t.export_lean(proofs,a.out/'proofs.lean')
    (a.out/'research-receipt.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
