"""Larger OOD DAG proposal search using shared operand geometry and exact checks."""
import argparse,gzip,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import *
from benchmark_r38_dependency_geometry import BUDGETS,metrics,test_rank
from benchmark_r38_proof_ranker import predict,aggregate
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel

DOMAIN=np.array(list(itertools.product(range(8),repeat=4)),dtype=np.int64)
def generate():
    rng=np.random.default_rng(3803101);cases=[]
    x,y,z,t=map(var,range(4));leaves=(x,y,z,t,*map(const,range(8)))
    for family in range(6):
        for j in range(4):
            u=x
            for i in range(8):u=expr(rng.choice(list(OPS)).item(),u,(y,z,t,x,y,z,t,x)[i])
            v=expr(rng.choice(list(OPS)).item(),y,expr(rng.choice(list(OPS)).item(),z,t))
            w=expr(rng.choice(list(OPS)).item(),x,t)
            if family==0:e=expr('x',expr('x',u,v),expr('x',v,w))
            elif family==1:e=expr('s',expr('p',u,v),expr('p',w,v))
            elif family==2:e=expr('o',expr('a',u,v),expr('a',u,expr('n',v,const(0))))
            elif family==3:e=expr('a',expr('o',u,v),expr('o',u,expr('n',v,const(0))))
            elif family==4:e=expr('a',expr('x',u,w),expr('x',v,w))
            else:e=expr(rng.choice(list(OPS)).item(),expr(rng.choice(list(OPS)).item(),u,v),expr(rng.choice(list(OPS)).item(),v,w))
            ds=tuple(dict.fromkeys((*descendants(e)[:-1],*leaves)));cheap=[n for n in ds if cost(n)<cost(e)]
            possible=sorted(set(expr(o,a,b) for o,a,b in itertools.product(OPS,ds,ds) if cost(expr(o,a,b))<cost(e)),key=repr)
            cheap.extend(p for p in possible if p not in cheap)
            ids=rng.choice(len(DOMAIN),44,replace=False)
            cases.append({'family':family,'expression':e,'candidates':cheap,'proposal_ids':ids[:12].tolist(),'heldout_ids':ids[12:].tolist(),'audit_ids':rng.choice(len(cheap),128,replace=False).tolist()})
    return cases
def prepare(cases):
    results=[]
    for c in cases:
        e=c['expression'];cs=c['candidates'];t=verify_values(e,DOMAIN);assert np.array_equal(t,ripple_word(e,DOMAIN))
        truth=[];witness=[];costs=list(map(cost,cs));d=[]
        for cand in cs:
            q=verify_values(cand,DOMAIN);assert np.array_equal(q,ripple_word(cand,DOMAIN))
            bad=np.flatnonzero(q!=t);truth.append(not len(bad));witness.append(None if not len(bad) else int(bad[0]))
            d.append(float(np.mean(q[c['proposal_ids']]!=t[c['proposal_ids']])))
        results.append({'truth':truth,'counterexample_domain_indices':witness,'costs':costs,'heldout_labels':t[c['heldout_ids']].tolist(),'exact_sample_distance':d})
    return results

def features(base,p,e,cand):
    d=.5*np.abs(base-p).sum(1);be=-(base*np.log(np.clip(base,1e-12,1))).sum(1);pe=-(p*np.log(np.clip(p,1e-12,1))).sum(1)
    n=cost(e);m=cost(cand)
    return [d.mean(),d.max(),d.min(),d.std(),np.mean(base.argmax(1)==p.argmax(1)),np.mean(np.abs(be-pe)),m,n,n-m,(n-m)/n,depth(e)-depth(cand),float(m==0)]

def evaluate(cases,v,k,ranker):
    rows_by_route={n:[] for n in ('raw_tv','probability','utility','exact_sample','no_rewrite','utility_cheapest10','utility_ensemble10')}
    perf=[]
    for ci,(c,ver) in enumerate(zip(cases,v)):
        e=c['expression'];cs=c['candidates'];px=DOMAIN[c['proposal_ids']];hx=DOMAIN[c['heldout_ids']];t=np.array(ver['heldout_labels']);cx=np.array(ver['costs']);saves=cost(e)-cx;truth=ver['truth']
        base=factor_marginals(e,px,k);start=time.perf_counter();ps=list(shared_candidate_marginals(cs,px,k));elapsed=time.perf_counter()-start
        audit=c['audit_ids'];az=[cs[i] for i in audit]
        start=time.perf_counter();joint=list(shared_candidate_marginals(az,px,k));joint_secs=time.perf_counter()-start
        start=time.perf_counter();separate=[factor_marginals(z,px,k) for z in az];sep_secs=time.perf_counter()-start
        err=max(float(np.max(abs(a-b))) for a,b in zip(joint,separate));assert err<1e-11
        err_full=max(float(np.max(abs(ps[i]-b))) for i,b in zip(audit,separate));assert err_full<1e-11
        perf.append({'case':ci,'candidates':len(cs),'complete_shared_seconds':elapsed,'matched_128_shared_seconds':joint_secs,'matched_128_separate_seconds':sep_secs,'error':max(err,err_full)})
        f=np.array([features(base,p,e,cand) for p,cand in zip(ps,cs)]);p=predict(f,ranker);tv=f[:,0];d=ver['exact_sample_distance']
        orders={
          'raw_tv':sorted(range(len(cs)),key=lambda i:(tv[i],cx[i],i)),
          'probability':sorted(range(len(cs)),key=lambda i:(-p[i],cx[i],i)),
          'utility':sorted(range(len(cs)),key=lambda i:(-p[i]*saves[i],cx[i],i)),
          'exact_sample':sorted(range(len(cs)),key=lambda i:(d[i],cx[i],i))}
        for name,order in {**orders,'no_rewrite':[],'utility_cheapest10':orders['utility'],'utility_ensemble10':orders['utility']}.items():
            first=next((i for i in order[:3] if truth[i]),None);accepted=[i for i in order[:10] if truth[i]]
            if name in ('utility_cheapest10','utility_ensemble10'):
                first=min(accepted,key=lambda i:(cx[i],i),default=None)
            chosen=e if first is None else cs[first]
            if first is not None:assert certify(e,chosen,DOMAIN)==(True,None)
            st=time.perf_counter()
            if name=='utility_ensemble10':
                for i in accepted:assert certify(e,cs[i],DOMAIN)==(True,None)
                seq=[e]+[cs[i] for i in accepted];pred=np.mean([factor_marginals(z,hx,k) for z in seq],axis=0);n=sum(map(cost,seq))
            else:pred=factor_marginals(chosen,hx,k);n=cost(chosen)
            rows_by_route[name].append({'case':ci,'selected':first,'operations':n,'metrics':metrics(pred,t),'ranking':test_rank(order,truth,cx,cost(e)),
                'best_three_saved':max((int(saves[i]) for i in order[:3] if truth[i]),default=0),'best_ten_saved':max((int(saves[i]) for i in accepted),default=0),'order_top10':order[:10],'prediction_seconds':time.perf_counter()-st})
    return rows_by_route,{name:{**aggregate(rows),'best_ten_saved':sum(r['best_ten_saved'] for r in rows)} for name,rows in rows_by_route.items()},perf

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    cases=generate();v=prepare(cases);h=hashlib.sha256(json.dumps(cases,separators=(',',':')).encode()).hexdigest()
    result={'dataset_sha256':h,'cases':cases,'verification':v,'attainable_cases':sum(any(r['truth']) for r in v),'candidates':sum(len(c['candidates']) for c in cases),'true_candidates':sum(sum(r['truth']) for r in v),'panels':[]}
    print('DATA',h,'attainable',result['attainable_cases'],'candidates',result['candidates'],'true',result['true_candidates'],flush=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    ranks=json.loads(gzip.decompress((a.out/'proof_ranker_results.json.gz').read_bytes()))
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];m=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
            rank=next(rr for rr in ranks['panels'][i]['arms'] if rr['arm']==arm['arm']);w2=a.out/rank['ranker_file'];assert sha(w2)==rank['ranker_sha256']
            f=dict(np.load(w2,allow_pickle=False));rows,summary,perf=evaluate(cases,v,k,f)
            speed=sum(x['matched_128_separate_seconds'] for x in perf)/sum(x['matched_128_shared_seconds'] for x in perf)
            rr={'arm':arm['arm'],'weight_sha256':sha(w),'ranker_sha256':sha(w2),'summary':summary,'rows':rows,'perf':perf,'matched_shared_speedup':speed,'max_error':max(x['error'] for x in perf)}
            panel['arms'].append(rr);print('ARM',i,arm['arm'],'speed',speed,'maxerr',rr['max_error'],{n:(s['rank']['3']['accepted'],s['rank']['3']['saved'],s['metrics']['word_accuracy'],s['best_ten_saved']) for n,s in summary.items()},flush=True)
            (a.out/'shared_geometry_results.json.gz').write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
if __name__=='__main__':main()
