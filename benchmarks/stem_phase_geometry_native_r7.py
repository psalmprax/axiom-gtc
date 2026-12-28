"""Fresh robustness check and optimized score-only phase geometry.

No model weights are changed. Compare real proof traces of optimized
execution against the original feature/torch path. A separate third
panel exercises predeclared symbolic-first fallback policies.
"""
import argparse,functools,gzip,itertools,json,random,statistics,time
from pathlib import Path
import numpy as np
from scipy.special import erf
import torch
import stem_phase_geometry_r7 as r
import stem_phase_geometry_listwise_r7 as lw
import stem_phase_geometry_portfolio_r7 as p
from axiom_gtc.proof_obligation_geometry import (obligation_chart,obligation_chart_dijkstra,candidate_geometry,
    candidate_geometry_cost_only,cost_only_signature,_signature_cost_only)

class PortableRanker:
    def __init__(self,m):
        self.model=m;self.geometry=m.geometry
        self.w={k:v.detach().numpy().copy() for k,v in m.state_dict().items()}
        self.engine=getattr(m.quantum,'engine',None)
    def __call__(self,x):
        w=self.w;x=np.asarray(x,np.float32)
        a=x@w['body.0.weight'].T+w['body.0.bias'];a=a*.5*(1+erf(a/np.float32(np.sqrt(2))))
        x=np.tanh(a@w['body.2.weight'].T+w['body.2.bias'])
        if self.engine is None:
            a=x@w['quantum.0.weight'].T+w['quantum.0.bias'];x=a*.5*(1+erf(a/np.float32(np.sqrt(2))))
        else:x=self.engine.features(x,w['quantum.theta']).astype(np.float32)
        return (x@w['head.weight'].T+w['head.bias']).ravel()

def native_factory(model,priority=True,check=None,tie_guard=False):
    scorer=PortableRanker(model);cache={};stats=dict(scores=0,calls=0)
    def rank(ctx,g,aa):
        aa=sorted(aa,key=r.c.tier)
        for tier,grp in itertools.groupby(aa,key=r.c.tier):
            group=tuple(grp)
            if tier==0 or len(group)==1:yield from group;continue
            k=(ctx,g,group)
            if k not in cache:
                x=[]
                for a in group:
                    b=r.features(ctx,g,a)
                    x.append(b+r.features(ctx,g,a,True)[33:] if model.geometry else b)
                values=np.asarray(x,np.float32);s=scorer(values)
                near=tie_guard and len(s)>1 and float(np.min(np.diff(np.sort(s))))<=1e-5
                if check is not None or near:
                    with torch.no_grad():truth=model(torch.from_numpy(values)).numpy()
                    if check is not None:
                        check['max_score_error']=max(check['max_score_error'],float(np.max(abs(s-truth))))
                        check['score_count']+=len(s)
                    if near:s=truth
                    if check is not None:
                        check['orders_different']+=tuple(np.argsort(-s,kind='stable'))!=tuple(np.argsort(-truth,kind='stable'))
                        check['tie_fallbacks']=check.get('tie_fallbacks',0)+int(near)
                stats['calls']+=1;stats['scores']+=len(s)
                def priority_key(i):
                    if not priority:return (0,-s[i])
                    ch=r.c.children(ctx,g,group[i]);verified=all(cost_only_signature(cx,gx)[0] for cx,gx in ch)
                    return (int(not verified),-s[i])
                cache[k]=tuple(group[i] for i in sorted(range(len(group)),key=priority_key))
            yield from cache[k]
    return rank,stats

def runtime(rows,cap,model,optimized,check=None,tie_guard=False):
    original=(r.obligation_chart,r.candidate_geometry)
    r.obligation_chart,r.candidate_geometry=(obligation_chart_dijkstra,candidate_geometry_cost_only) if optimized else (obligation_chart,candidate_geometry)
    _signature_cost_only.cache_clear();obligation_chart_dijkstra.cache_clear();obligation_chart.cache_clear();r.features.cache_clear()
    try:
        f=(lambda:native_factory(model,True,check,tie_guard)) if optimized else (lambda:lw.rank_factory(model,True))
        return r.run_rows(rows,f,cap)
    finally:r.obligation_chart,r.candidate_geometry=original

def real_replay(rows,model,tie_guard=False):
    check=dict(max_score_error=0.,score_count=0,orders_different=0)
    a=runtime(rows,32,model,False);b=runtime(rows,32,model,True,check,tie_guard)
    def invariant(z):return [(x['id'],x['proved'],x['nodes'],x['proof_hash']) for x in z['rows']]
    exact=invariant(a)==invariant(b)
    runs={'original':[],'optimized':[]};rng=random.Random(921703)
    for rep in range(7):
        keys=list(runs);rng.shuffle(keys)
        for key in keys:
            z=runtime(rows,32,model,key=='optimized',tie_guard=tie_guard)
            if exact:assert invariant(z)==invariant(a)
            runs[key].append(z['seconds'])
    med={k:statistics.median(v) for k,v in runs.items()}
    return dict(exact_trace=exact,check=check,proved_original=a['proved'],proved_optimized=b['proved'],
        positive_nodes_original=a['positive_nodes'],positive_nodes_optimized=b['positive_nodes'],
        medians=med,speedup=med['original']/med['optimized'],timings=runs)

def main():
    q=argparse.ArgumentParser();q.add_argument('--pairwise',required=True,type=Path);q.add_argument('--listwise',required=True,type=Path)
    q.add_argument('--portfolio',required=True,type=Path);q.add_argument('--out',required=True,type=Path);a=q.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    li=json.loads((a.listwise/'research-receipt.json').read_text())
    phase=p.load_model(*li['selected']['phase'],a.listwise,listwise=True)
    classical=p.load_model(*li['selected']['classical'],a.listwise,listwise=True)
    # Third root-disjoint panel, including all actual augmentation streams.
    parts=r.t.dataset();known,_=r.all_known(parts)
    aug,known=r.certified_family_panel(r.stress.templates,known,729201,15,max_tokens=72)
    va,known=r.certified_family_panel(r.stress.templates,known,729202,5,max_tokens=72)
    known.update(r.c.canonical_state((),x['formula']) for x in r.ind.load_panel())
    for path in (a.pairwise/'sealed-panel.json.gz',a.portfolio/'sealed-second-panel.json.gz'):
        known.update(r.c.canonical_state((),x['formula']) for x in p.rows_from(path))
    fresh,known=r.certified_family_panel(r.new_templates,known,729501,4)
    neg,known=r.negatives(known,729502,8);fresh+=neg;random.Random(729503).shuffle(fresh)
    for x in fresh:
        assert r.ind.check_proof(x['formula'],x['certificate']) if x['expected'] else r.ind.verify_model(x['formula'],x['countermodel'])
    panel=a.out/'sealed-third-panel.json.gz';panel.write_bytes(gzip.compress(json.dumps(fresh,separators=(',',':')).encode(),mtime=0))
    replay=real_replay(fresh,phase);print('NATIVE EQUIVALENCE',replay,flush=True)
    # Fixed adaptive fallback: symbolic attempts only one quarter of budget,
    # then exact certified chart. This policy is new and not chosen by scoring
    # the third panel. Report both phase and classical fallback controls.
    pf=lambda:native_factory(phase) if replay['exact_trace'] else lw.rank_factory(phase,True)
    cf=lambda:native_factory(classical) if replay['exact_trace'] else lw.rank_factory(classical,True)
    policies={'symbolic':(('symbolic',None),),
        'compact-phase':(('compact-phase',None),),'compact-classical':(('compact-classical',None),),
        'compact-geometry':(('compact-geometry',None),),
        'symbolic-then-phase':(('symbolic',.25),('compact-phase',None)),
        'symbolic-then-classical':(('symbolic',.25),('compact-classical',None)),
        'symbolic-then-geometry':(('symbolic',.25),('compact-geometry',None))}
    result=dict(scope='New third independently verified panel; fixed symbolic-first fallback; native execution admitted only on matching complete trace',
        panel_sha256=r.sha(panel),positive=sum(x['expected'] for x in fresh),negative=len(neg),native_replay=replay,
        selected_models=li['selected'],results={})
    proofs={'independent_witnesses':{'heldout':[(x['formula'],x['certificate']) for x in fresh if x['expected']]}}
    for cap in (32,64,128):
        result['results'][str(cap)]={}
        for name,policy in policies.items():
            terms=[];z=p.evaluate(fresh,cap,policy,pf,cf,proofs=terms if cap==128 else None)
            result['results'][str(cap)][name]=z
            if cap==128:proofs[name]={'heldout':terms}
            print(cap,name,z['proved'],z['positive_nodes'],round(z['seconds'],4),flush=True)
    ref=[]
    for item in neg:
        w,n=r.integrated.countermodel(item['formula']);assert w is not None and r.ind.verify_model(item['formula'],w)
        ref.append(dict(id=item['id'],tested=n,countermodel=w))
    result['independent_refutations']=ref
    result['lean_exported']=r.t.export_lean(proofs,a.out/'proofs.lean')
    (a.out/'research-receipt.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
