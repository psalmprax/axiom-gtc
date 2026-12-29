"""Transfer learned modulo-8 proposals to integer polynomial equality proofs."""
import argparse,gzip,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r39_proof_search import *
from axiom_gtc.r38_dependency_geometry import factor_marginals,cached_shared_candidate_marginals
from benchmark_r39_witness_search import aggregate
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel

def P(a,b):return ('p',a,b)
def S(a,b):return ('s',a,b)
def M(a,b):return ('m',a,b)
def C(i):return ('c',i)
def V(i):return ('v',i)
def project(e):
    if e[0]=='v':return e
    if e[0]=='c':return C(e[1]%8)
    return ('x' if e[0]=='m' else e[0],project(e[1]),project(e[2]))
def mul_kernel(k):
    # Repeated learned addition. No multiplication table enters this path.
    out=k.copy();add=k[4];mult=np.empty((8,8,8))
    for a in range(8):
        p=np.eye(8)[0]
        for b in range(8):
            mult[a,b]=p;p=p@add[:,a,:]
    assert np.max(abs(mult.sum(-1)-1))<1e-12
    out[0]=mult;return out

def grammar(e):
    ds=tuple(dict.fromkeys((*polynomial_nodes(e)[:-1],*map(V,range(3)),*map(C,(-8,-2,-1,0,1,2,3,8)))))
    pool=[n for n in ds if polynomial_cost(n)<polynomial_cost(e)]
    for o,u,v in itertools.product(('p','s','m'),ds,ds):
        q=(o,u,v)
        if polynomial_cost(q)<polynomial_cost(e):pool.append(q)
    # Generic common-factor proposal: only syntax inspected, no verifier truth.
    # Enumerate both inner operands on outer +/-, not just known successful rules.
    if e[0] in ('p','s') and e[1][0]=='m' and e[2][0]=='m':
        for a,b in (e[1][1:],e[1][1:][::-1]):
            for c,d in (e[2][1:],e[2][1:][::-1]):
                if a==c:
                    q=M(a,(e[0],b,d))
                    if polynomial_cost(q)<polynomial_cost(e):pool.append(q)
    return sorted(set(pool),key=repr)

def generate(seed=39004):
    rng=np.random.default_rng(seed);x,y,z=map(V,range(3));cases=[]
    for f in range(6):
        for j in range(4):
            a,b,c=map(int,rng.choice(np.arange(-7,8),3,replace=False));u=P(x,C(a));v=P(y,C(b));w=S(z,C(c))
            if f==0:e=P(M(u,v),M(u,w))
            elif f==1:e=S(P(M(S(u,v),P(u,v)),M(v,v)),C(0))
            elif f==2:e=S(M(v,u),M(w,u))
            elif f==3:e=P(M(P(u,v),w),M(v,u))
            elif f==4:e=P(P(u,M(C(8),v)),C(8))
            else:e=S(P(M(u,v),M(w,v)),M(P(u,w),v))
            cs=grammar(e);costs=list(map(polynomial_cost,cs));sample=rng.integers(-4,5,(12,3))
            orig=polynomial_coefficients(e);truth=[];alias=[];pv=polynomial_eval(e,sample);dist=[]
            full_mod=np.array(list(itertools.product(range(8),repeat=3)))
            mv=polynomial_eval(e,full_mod)%8
            for q in cs:
                ok=polynomial_coefficients(q)==orig;truth.append(ok)
                ali=np.array_equal(polynomial_eval(q,full_mod)%8,mv) and not ok;alias.append(ali)
                if ok or ali:vv,_,_=polynomial_verify(e,q);assert vv==ok
                dist.append(float(np.mean(polynomial_eval(q,sample)!=pv)))
            cases.append({'e':e,'candidates':cs,'truth':truth,'alias':alias,'sample':sample,'costs':costs,'distance':dist,'family':f})
    return cases

def run(c,scores,route,budget):
    e=c['e'];cs=c['candidates'];costs=c['costs'];metas=[]
    def verify(i):
        ok,ce,meta=polynomial_verify(e,cs[i]);metas.append(meta);return ok,ce
    def wvals(ids,w):return [int(polynomial_eval(cs[j],np.array([w],dtype=object))[0]) for j in ids]
    res=(monotone_proof_search(cs,scores,costs,verify,wvals,budget) if route=='monotone' else proof_search(cs,scores,costs,verify,wvals,budget) if route=='feedback' else static_search(cs,scores,costs,verify,budget))
    if res['accepted'] is not None:assert c['truth'][res['accepted']]
    res['saved']=0 if res['accepted'] is None else polynomial_cost(e)-costs[res['accepted']]
    res['proof_grid_points']=sum(m['grid_points'] for m in metas);res['alias_rejections']=sum(c['alias'][v['candidate']] for v in res['checks'] if not v['accepted'])
    return res

def summarize(rows):
    return {**aggregate(rows),'proof_grid_points':sum(r['proof_grid_points'] for r in rows),'alias_rejections':sum(r['alias_rejections'] for r in rows)}
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args();cases=generate()
    data=[{'family':c['family'],'expression':c['e'],'candidates_sha256':hashlib.sha256(json.dumps(c['candidates'],separators=(',',':')).encode()).hexdigest(),'candidate_count':len(c['candidates']),'sample':c['sample'].tolist(),'valid_count':sum(c['truth']),'modular_alias_count':sum(c['alias'])} for c in cases]
    result={'cases':data,'attainable_cases':sum(any(c['truth']) for c in cases),'candidate_count':sum(len(c['candidates']) for c in cases),'valid_candidates':sum(sum(c['truth']) for c in cases),'modular_alias_candidates':sum(sum(c['alias']) for c in cases),'panels':[]}
    print('DATA',result['attainable_cases'],result['candidate_count'],result['valid_candidates'],result['modular_alias_candidates'],flush=True)
    controls={}
    for mode in ('static','feedback'):
        for b in (3,10):
            name=f'exact_sample_{mode}_{b}';rows=[run(c,c['distance'],mode,b) for c in cases];controls[name]={'summary':summarize(rows),'rows':rows}
    result['controls']=controls;print('CONTROLS',{k:v['summary'] for k,v in controls.items()},flush=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];m=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256'];k=mul_kernel(k)
            rows_by_route={label:[] for label in ('static_3','static_10','feedback_3','feedback_10')};t0=time.perf_counter()
            for c in cases:
                e=project(c['e']);cs=list(map(project,c['candidates']));sample=c['sample']%8
                base=factor_marginals(e,sample,k);ps=cached_shared_candidate_marginals(cs,sample,k)
                tv=[float(.5*np.abs(base-p).sum(1).mean()) for p in ps]
                for label in rows_by_route:
                    mode,b=label.split('_');rows_by_route[label].append(run(c,tv,mode,int(b)))
            res={'arm':arm['arm'],'weight_sha256':sha(w),'elapsed':time.perf_counter()-t0,'summary':{l:summarize(rows) for l,rows in rows_by_route.items()},'rows':rows_by_route}
            panel['arms'].append(res);print(i,arm['arm'],res['summary'],flush=True)
            a.out.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
if __name__=='__main__':main()
