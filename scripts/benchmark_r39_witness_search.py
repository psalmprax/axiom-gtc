"""Fresh wide finite-domain CEGIS proof search; candidate proof not used in score."""
import argparse,gzip,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import *
from axiom_gtc.r39_proof_search import proof_search,static_search,monotone_proof_search
from benchmark_r39_proof_training import generate
from benchmark_r38_shared_geometry import features
from benchmark_r38_proof_ranker import predict
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel
DOMAIN=np.array(list(itertools.product(range(8),repeat=4)),dtype=np.int64)
def grammar(e):
    ds=tuple(dict.fromkeys((*descendants(e)[:-1],*map(var,range(4)),*map(const,range(8)))))
    cheap=[n for n in ds if cost(n)<cost(e)]
    possible=sorted(set(expr(o,a,b) for o,a,b in itertools.product(OPS,ds,ds) if cost(expr(o,a,b))<cost(e)),key=repr)
    return list(dict.fromkeys((*cheap,*possible)))
def fast_values(es,xs):
    # Share exact operand values; no truth labels or verifier oracle are read.
    memo={}
    def get(x):
        if x in memo:return memo[x]
        op=x[0]
        if op=='v':v=xs[:,x[1]]
        elif op=='c':v=np.full(len(xs),x[1],dtype=np.int64)
        else:
            l,r=get(x[1]),get(x[2])
            if op=='x':v=l^r
            elif op=='a':v=l&r
            elif op=='o':v=l|r
            elif op=='n':v=7^(l^r)
            elif op=='p':v=(l+r)%8
            elif op=='s':v=(l-r)%8
            else:raise ValueError(op)
        memo[x]=v;return v
    for e in es:yield get(e)
def generate_cases(seed=39003):
    raw=generate(seed,True);rng=np.random.default_rng(seed);out=[]
    for j,(e,x) in enumerate(raw):
        if j%8>=4:continue
        cs=grammar(e);ids=rng.choice(len(DOMAIN),12,replace=False);sample=DOMAIN[ids]
        v=verify_values(e,DOMAIN);assert np.array_equal(v,ripple_word(e,DOMAIN))
        truth=[];witness=[];costs=list(map(cost,cs));d=[]
        for i,b in enumerate(fast_values(cs,DOMAIN)):
            bad=np.flatnonzero(b!=v);ok=not len(bad);truth.append(ok);witness.append(None if ok else int(bad[0]))
            if ok or i%127==0:assert np.array_equal(b,ripple_word(cs[i],DOMAIN))
            d.append(float(np.mean(b[ids]!=v[ids])))
        out.append({'e':e,'candidates':cs,'truth':truth,'costs':costs,'sample':sample,'sample_distance':d,'witnesses':witness})
    return out
def run_case(c,scores,route,budget):
    e=c['e'];cs=c['candidates'];costs=c['costs'];v=verify_values(e,DOMAIN)
    def verify(i):
        b=verify_values(cs[i],DOMAIN);bad=np.flatnonzero(v!=b)
        if not len(bad):
            assert np.array_equal(b,ripple_word(cs[i],DOMAIN));return True,None
        j=int(bad[0]);x=DOMAIN[[j]];assert verify_values(e,x)[0]!=verify_values(cs[i],x)[0]
        return False,(tuple(map(int,x[0])),int(v[j]))
    def wvals(ids,w):return [int(v[0]) for v in fast_values((cs[j] for j in ids),np.array([w]))]
    run=(monotone_proof_search(cs,scores,costs,verify,wvals,budget) if route=='monotone' else proof_search(cs,scores,costs,verify,wvals,budget) if route=='feedback' else static_search(cs,scores,costs,verify,budget))
    if run['accepted'] is not None:assert c['truth'][run['accepted']]
    run['saved']=0 if run['accepted'] is None else cost(e)-costs[run['accepted']]
    return run
def aggregate(rows):
    return {'accepted':sum(r['accepted'] is not None for r in rows),'saved':sum(r['saved'] for r in rows),'proof_calls':sum(len(r['checks']) for r in rows),'witness_evaluations':sum(r['witness_evaluations'] for r in rows)}
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args();cases=generate_cases()
    data=[{'e':c['e'],'candidates_sha256':hashlib.sha256(json.dumps(c['candidates'],separators=(',',':')).encode()).hexdigest(),'candidate_count':len(c['candidates']),'sample':c['sample'].tolist(),'truth_count':sum(c['truth']),'truth_sha256':hashlib.sha256(bytes(c['truth'])).hexdigest(),'witness_sha256':hashlib.sha256(json.dumps(c['witnesses']).encode()).hexdigest()} for c in cases]
    result={'cases':data,'attainable_cases':sum(any(c['truth']) for c in cases),'candidate_count':sum(len(c['candidates']) for c in cases),'valid_candidates':sum(sum(c['truth']) for c in cases),'panels':[]}
    print('DATA',result['attainable_cases'],result['candidate_count'],result['valid_candidates'],flush=True)
    controls={}
    for mode in ('static','feedback'):
        for b in (3,10):
            name=f'exact_sample_{mode}_{b}';rows=[run_case(c,c['sample_distance'],mode,b) for c in cases];controls[name]={'summary':aggregate(rows),'rows':rows}
    result['controls']=controls
    print('CONTROLS',{k:v['summary'] for k,v in controls.items()},flush=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    ranks=json.loads(gzip.decompress((ROOT/'benchmarks/r38_stem/proof_ranker_results.json.gz').read_bytes()))
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];m=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
            rank=next(rr for rr in ranks['panels'][i]['arms'] if rr['arm']==arm['arm']);w2=ROOT/'benchmarks/r38_stem'/rank['ranker_file'];assert sha(w2)==rank['ranker_sha256'];f=dict(np.load(w2,allow_pickle=False))
            rows_by_route={label:[] for label in ('tv_static_3','tv_static_10','utility_static_3','utility_static_10','tv_feedback_3','tv_feedback_10')}
            t0=time.perf_counter()
            for c in cases:
                e=c['e'];cs=c['candidates'];sample=c['sample'];base=factor_marginals(e,sample,k)
                ps=cached_shared_candidate_marginals(cs,sample,k);x=np.array([features(base,p,e,z) for p,z in zip(ps,cs)])
                tv=x[:,0];utility=-predict(x,f)*(cost(e)-np.array(c['costs']))
                for label in rows_by_route:
                    kind,mode,b=label.split('_');rows_by_route[label].append(run_case(c,tv if kind=='tv' else utility,mode,int(b)))
            res={'arm':arm['arm'],'weight_sha256':sha(w),'ranker_sha256':sha(w2),'elapsed':time.perf_counter()-t0,'summary':{l:aggregate(rows) for l,rows in rows_by_route.items()},'rows':rows_by_route}
            panel['arms'].append(res);print(i,arm['arm'],res['summary'],flush=True)
            a.out.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
if __name__=='__main__':main()
