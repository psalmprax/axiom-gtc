"""Proof-trained ranking; heldout families differ from training grammar templates."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import *
from benchmark_r38_dependency_geometry import DOMAIN,BUDGETS,generate,prepare,metrics,test_rank,summarize
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel

def feature_matrix(cases,k):
    blocks=[]
    for c in cases:
        e=c['expression'];cs=c['candidates'];px=DOMAIN[c['proposal_ids']]
        base=factor_marginals(e,px,k);be=-(base*np.log(np.clip(base,1e-12,1))).sum(1)
        features=[]
        for cand in cs:
            p=factor_marginals(cand,px,k);d=.5*np.abs(base-p).sum(1)
            pe=-(p*np.log(np.clip(p,1e-12,1))).sum(1)
            n=cost(e);m=cost(cand)
            features.append([d.mean(),d.max(),d.min(),d.std(),np.mean(base.argmax(1)==p.argmax(1)),np.mean(np.abs(be-pe)),m,n,n-m,(n-m)/n,depth(e)-depth(cand),float(m==0)])
        blocks.append(np.array(features))
    return np.array(blocks)

def fit(x,y):
    # Independent standardized ridge logistic training, no optimizer dependence.
    x=x.reshape(-1,x.shape[-1]);y=y.ravel()
    mean=x.mean(0);std=x.std(0);std[std<1e-12]=1;z=(x-mean)/std
    w=np.zeros(z.shape[1]);b=0.;weights=np.where(y,.5/y.mean(),.5/(1-y.mean()))
    for _ in range(500):
        p=1/(1+np.exp(-np.clip(z@w+b,-40,40)));r=weights*(p-y)
        w-=.1*((z.T@r)/len(y)+.01*w);b-=.1*r.mean()
    return dict(mean=mean,std=std,weight=w,bias=np.array(b))
def predict(x,f):
    return 1/(1+np.exp(-np.clip((x-f['mean'])/f['std']@f['weight']+f['bias'],-40,40)))
def aggregate(rows):
    m={k:sum(r['metrics'][k] for r in rows) for k in ('words','word_hits','bit_hits','nll_sum')}
    m.update(word_accuracy=m['word_hits']/m['words'],bit_accuracy=m['bit_hits']/(3*m['words']),nll=m['nll_sum']/m['words'])
    return {'metrics':m,'rank':{str(b):{v:sum(r['ranking'][str(b)][v] for r in rows) for v in ('accepted','checks','saved')} for b in BUDGETS},
            'best_three_saved':sum(r['best_three_saved'] for r in rows),'operations':sum(r['operations'] for r in rows),'prediction_seconds':sum(r['prediction_seconds'] for r in rows)}

def evaluate(cases,v,k,x,ranker,structural):
    pr=predict(x,ranker);sx=x.copy();sx[:,:,:6]=0;ps=predict(sx,structural)
    rows_by_route={n:[] for n in ('raw_tv','learned_probability','learned_utility','structural','exact_sample','none')}
    for ci,(c,ver) in enumerate(zip(cases,v)):
        e=c['expression'];cs=c['candidates'];cx=np.array(ver['costs']);saves=cost(e)-cx;truth=ver['truth']
        tv=x[ci,:,0];p=pr[ci];s=ps[ci];exact=verify_values(e,DOMAIN[c['proposal_ids']]);d=[np.mean(verify_values(cand,DOMAIN[c['proposal_ids']])!=exact) for cand in cs]
        orders={
          'raw_tv':sorted(range(len(cs)),key=lambda i:(tv[i],cx[i],i)),
          'learned_probability':sorted(range(len(cs)),key=lambda i:(-p[i],cx[i],i)),
          'learned_utility':sorted(range(len(cs)),key=lambda i:(-p[i]*saves[i],cx[i],i)),
          'structural':sorted(range(len(cs)),key=lambda i:(-s[i],cx[i],i)),
          'exact_sample':sorted(range(len(cs)),key=lambda i:(d[i],cx[i],i)),
          'none':[]}
        for name,order in orders.items():
            first=next((i for i in order[:3] if truth[i]),None);chosen=e if first is None else cs[first]
            # Replay proof independently at actual selection boundary.
            if first is not None:assert certify(e,chosen,DOMAIN)==(True,None)
            t0=time.perf_counter();pred=factor_marginals(chosen,DOMAIN[c['heldout_ids']],k);elapsed=time.perf_counter()-t0
            rows_by_route[name].append({'case':ci,'selected':first,'operations':cost(chosen),'metrics':metrics(pred,np.array(ver['heldout_labels'])),
                'ranking':test_rank(order,truth,cx,cost(e)),'best_three_saved':max((int(saves[i]) for i in order[:3] if truth[i]),default=0),'order':order,'prediction_seconds':elapsed})
    return rows_by_route,{n:aggregate(rows) for n,rows in rows_by_route.items()}

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    train=generate(3803001)+generate(3803003);test=generate(3803002,True)
    assert not {c['expression'] for c in train}&{c['expression'] for c in test}
    tr=prepare(train);te=prepare(test);y=np.array([v['truth'] for v in tr],bool)
    sha_cases=lambda rows:hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
    result={'train_sha256':sha_cases(train),'test_sha256':sha_cases(test),'train_cases':train,'test_cases':test,'train_verification':tr,'test_verification':te,'train_positives':int(y.sum()),'test_attainable':sum(v['attainable'] for v in te),'test_positives':sum(sum(v['truth']) for v in te),'controls':summarize(te),'panels':[]}
    print('DATA',result['train_sha256'],result['test_sha256'],'train positives',result['train_positives'],'test attainable',result['test_attainable'],'test positives',result['test_positives'],flush=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256']
            m=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
            t0=time.perf_counter();tx=feature_matrix(train,k);vx=feature_matrix(test,k)
            f=fit(tx,y);sx=tx.copy();sx[:,:,:6]=0;sf=fit(sx,y)
            rankpath=a.out/f'panel{i}-{arm["arm"]}-ranker.npz';np.savez_compressed(rankpath,**{**f,**{'structural_'+n:v for n,v in sf.items()}})
            z=dict(np.load(rankpath,allow_pickle=False));assert np.array_equal(predict(vx,f),predict(vx,{k:z[k] for k in f}))
            rows,summary=evaluate(test,te,k,vx,f,sf);elapsed=time.perf_counter()-t0
            rr={'arm':arm['arm'],'weight_sha256':sha(w),'kernel_sha256':arm['kernel_sha256'],'ranker_file':rankpath.name,'ranker_sha256':sha(rankpath),'elapsed':elapsed,'summary':summary,'rows':rows}
            panel['arms'].append(rr);print('ARM',i,arm['arm'],{n:(s['rank']['3']['accepted'],s['rank']['3']['saved'],s['metrics']['word_accuracy'],s['best_three_saved']) for n,s in summary.items()},flush=True)
            (a.out/'proof_ranker_results.json.gz').write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
if __name__=='__main__':main()
