"""Domain-preserving learned proposal / exact rational calculus verification."""
import argparse,gzip,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r40_rational_proof import *
from axiom_gtc.r38_dependency_geometry import factor_marginals,cached_shared_candidate_marginals,independent_marginals
from benchmark_r39_polynomial_discovery import mul_kernel
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel
C=lambda n:('c',n);X0=('x',);P=lambda a,b:('p',a,b);S=lambda a,b:('s',a,b);M=lambda a,b:('m',a,b);D=lambda a,b:('d',a,b);Diff=lambda a:('D',a)
def formal_derivative(e):
    op=e[0]
    if op=='x':return C(1)
    if op=='c':return C(0)
    if op=='D':return formal_derivative(formal_derivative(e[1]))
    a,b=e[1:];l,r=formal_derivative(a),formal_derivative(b)
    if op=='p':return P(l,r)
    if op=='s':return S(l,r)
    if op=='m':return P(M(l,b),M(a,r))
    if op=='d':return D(S(M(l,b),M(a,r)),M(b,b))
    raise ValueError(op)
def simplify_proposal(e):
    # Heuristic syntax only; domain-changing rules are not trusted.
    if e[0] in ('x','c'):return e
    if e[0]=='D':return simplify_proposal(formal_derivative(e[1]))
    op=e[0];a,b=map(simplify_proposal,e[1:])
    if op=='p':
        if a==C(0):return b
        if b==C(0):return a
    if op=='s':
        if b==C(0):return a
        if a==b:return C(0)
    if op=='m':
        if a==C(1):return b
        if b==C(1):return a
        if a==C(0) or b==C(0):return C(0)
    if op=='d':
        if b==C(1):return a
    return (op,a,b)
def project(e):
    op=e[0]
    if op=='x':return ('v',0)
    if op=='c':return ('c',e[1]%8)
    if op=='D':return project(formal_derivative(e[1]))
    return ({'m':'x','d':'a'}.get(op,op),project(e[1]),project(e[2]))
def proposal_kernel(k):
    out=mul_kernel(k);mult=out[0]
    # Bayes inversion with uniform quotient prior, preserve ambiguity.
    div=np.transpose(mult,(2,0,1)).copy()  # quotient prior c, b multiplier, output a
    # desired div[a,b,c] = mult[b,c,a]; above axes (2,0,1) exact
    div/=div.sum(-1,keepdims=True)
    assert np.max(abs(div.sum(-1)-1))<1e-12
    out[1]=div;return out
def grammar(e):
    ds=tuple(dict.fromkeys((*nodes(e)[:-1],X0,*map(C,(-2,-1,0,1,2,3)))))
    pool=[n for n in ds if cost(n)<cost(e)]
    for o,u,v in itertools.product(('p','s','m','d'),ds,ds):
        q=(o,u,v)
        if cost(q)<cost(e):pool.append(q)
    for u in ds:
        q=Diff(u)
        if cost(q)<cost(e):pool.append(q)
    if e[0]=='p' and e[1][0]==e[2][0]=='d' and e[1][2]==e[2][2]:
        q=D(P(e[1][1],e[2][1]),e[1][2])
        if cost(q)<cost(e):pool.append(q)
    if e[0]=='D':
        for q in (formal_derivative(e[1]),simplify_proposal(formal_derivative(e[1]))):
            if cost(q)<cost(e):pool.append(q)
    return sorted(set(pool),key=repr)
def generate():
    rng=np.random.default_rng(40003);cases=[]
    for f in range(6):
        for j in range(4):
            a,b,c=map(int,rng.choice(np.arange(-7,8),3,replace=False));u=P(X0,C(a));v=P(X0,C(b));w=P(X0,C(c))
            if f==0:e=P(D(u,v),D(w,v))
            elif f==1:e=D(M(u,v),v)
            elif f==2:e=Diff(M(u,u))
            elif f==3:e=Diff(D(u,u))
            elif f==4:e=Diff(D(C(1),u))
            else:
                q=P(M(u,u),C(1));e=D(q,q) if j%2==0 else Diff(D(X0,q))
            cs=grammar(e);costs=list(map(cost,cs));sample=rng.integers(-8,9,12).tolist();aform=rational_form(e)
            assert aform==sympy_form(e)
            truth=[];alias=[];distance=np.zeros(len(cs))
            for q in cs:
                bform=rational_form(q);ok=aform==bform;ali=aform[:2]==bform[:2] and aform[2]!=bform[2]
                truth.append(ok);alias.append(ali)
                if ok or ali:vv,_,_=rational_verify(e,q);assert vv==ok
            for x in sample:
                sig=witness_signatures([e,*cs],('int',x));distance+=np.array([s!=sig[0] for s in sig[1:]])/len(sample)
            cases.append({'family':f,'e':e,'candidates':cs,'truth':truth,'alias':alias,'sample':sample,'costs':costs,'distance':distance.tolist()})
    return cases

def run(c,scores,mode,budget,audit=False):
    e=c['e'];cs=c['candidates'];costs=c['costs'];time_cached=0.;time_naive=0.;cache_hits=0;cache_misses=0;checked=0
    def verify(i):return rational_verify(e,cs[i])
    def wvals(ids,w):
        nonlocal time_cached,time_naive,cache_hits,cache_misses,checked
        es=[cs[j] for j in ids];st={};t=time.perf_counter();v=witness_signatures(es,w,st);time_cached+=time.perf_counter()-t;cache_hits+=st['cache_hits'];cache_misses+=st['cache_misses']
        if audit:
            t=time.perf_counter();b=[witness_signatures([q],w)[0] for q in es];time_naive+=time.perf_counter()-t;assert b==v;checked+=len(es)
        return v
    res=typed_search(cs,scores,costs,verify,wvals,budget,monotone=(mode=='monotone'))
    if res['accepted'] is not None:assert c['truth'][res['accepted']]
    if res['pool_minimum']:assert costs[res['accepted']]==min(z for z,ok in zip(costs,c['truth']) if ok)
    res.update(saved=0 if res['accepted'] is None else cost(e)-costs[res['accepted']],domain_rejections=sum(not q.get('domain_equal',True) for q in res['checks'] if not q['accepted']),
        alias_rejections=sum(c['alias'][q['candidate']] for q in res['checks'] if not q['accepted']),cache_hits=cache_hits,cache_misses=cache_misses,cached_seconds=time_cached,naive_seconds=time_naive,naive_checked=checked)
    return res
def compare(c,scores,audit=False):
    r={}
    for b in (3,10):
        a=run(c,scores,'static',b);z=run(c,scores,'monotone',b,audit=audit and b==10)
        assert a['accepted'] is None or z['accepted'] is not None;assert z['saved']>=a['saved']
        r[f'static_{b}']=a;r[f'monotone_{b}']=z
    return r
def summarize(rows):
    out={}
    for n in rows[0]:
        rr=[r[n] for r in rows];out[n]={'accepted':sum(r['accepted'] is not None for r in rr),'saved':sum(r['saved'] for r in rr),'proof_calls':sum(len(r['checks']) for r in rr),'minima':sum(r['pool_minimum'] for r in rr)}
        out[n].update({k:sum(r[k] for r in rr) for k in ('witness_evaluations','domain_rejections','alias_rejections','cache_hits','cache_misses','naive_checked','cached_seconds','naive_seconds')})
    return out
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args();cases=generate()
    data=[{'family':c['family'],'expression':c['e'],'candidates_sha256':hashlib.sha256(json.dumps(c['candidates'],separators=(',',':')).encode()).hexdigest(),'candidate_count':len(c['candidates']),'sample':c['sample'],'valid_count':sum(c['truth']),'domain_alias_count':sum(c['alias'])} for c in cases]
    result={'cases':data,'attainable_cases':sum(any(c['truth']) for c in cases),'candidate_count':sum(len(c['candidates']) for c in cases),'true_candidates':sum(sum(c['truth']) for c in cases),'domain_alias_candidates':sum(sum(c['alias']) for c in cases),'panels':[]}
    print('DATA',result['attainable_cases'],result['candidate_count'],result['true_candidates'],result['domain_alias_candidates'],flush=True)
    rows=[compare(c,c['distance'],audit=i%4==0) for i,c in enumerate(cases)];result['exact_sample']={'summary':summarize(rows),'rows':rows};print('CONTROL',result['exact_sample']['summary'],flush=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];m=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256'];k=proposal_kernel(k)
            rows=[];fallback=0;t0=time.perf_counter()
            for ci,c in enumerate(cases):
                e=project(c['e']);cs=list(map(project,c['candidates']));sample=np.array(c['sample'],dtype=np.int64)[:,None]%8
                try:base=factor_marginals(e,sample,k)
                except OverflowError:base=independent_marginals(e,sample,k);fallback+=1
                try:ps=list(cached_shared_candidate_marginals(cs,sample,k))
                except OverflowError:
                    ps=[]
                    for z in cs:
                        try:p=factor_marginals(z,sample,k)
                        except OverflowError:p=independent_marginals(z,sample,k);fallback+=1
                        ps.append(p)
                scores=[float(.5*np.abs(base-p).sum(1).mean()) for p in ps]
                rows.append(compare(c,scores,audit=ci%4==0))
            res={'arm':arm['arm'],'weight_sha256':sha(w),'elapsed':time.perf_counter()-t0,'fallbacks':fallback,'summary':summarize(rows),'rows':rows}
            panel['arms'].append(res);print(i,arm['arm'],res['summary'],'fallback',fallback,flush=True)
            a.out.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
if __name__=='__main__':main()
