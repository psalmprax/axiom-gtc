"""Fresh preregistered neural proposals / exact finite-domain proof audit."""
import argparse,gzip,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import *
from benchmark_r37_stem_composition import ROOT,from_common,sha
from benchmark_r37_stem_learned_composition import kernel

SEED=3802901
BUDGETS=(1,3,5,10)
DOMAIN=np.array(list(itertools.product(range(8),repeat=3)),dtype=np.int64)
def generate(seed=SEED, new_families=False):
    rng=np.random.default_rng(seed);cases=[]
    x,y,z=map(var,range(3));leaves=(x,y,z,const(0),const(7));seen=set()
    for family in range(6):
        while sum(c['family']==family for c in cases)<8:
            u=x
            for i in range(4):u=expr(rng.choice(list(OPS)).item(),u,(y,z,x,y)[i])
            v=expr(rng.choice(list(OPS)).item(),y,z)
            if new_families:
                w=expr(rng.choice(list(OPS)).item(),x,z)
                if family==0:e=expr('x',expr('x',u,v),expr('x',v,w))
                elif family==1:e=expr('s',expr('p',u,v),expr('p',w,v))
                elif family==2:e=expr('o',expr('a',u,v),expr('a',u,expr('n',v,const(0))))
                elif family==3:e=expr('a',expr('o',u,v),expr('o',u,expr('n',v,const(0))))
                elif family==4:e=expr('a',expr('x',u,w),expr('x',v,w))
                else:e=expr(rng.choice(list(OPS)).item(),expr(rng.choice(list(OPS)).item(),u,v),expr(rng.choice(list(OPS)).item(),v,w))
            elif family==0:e=expr('x',expr('x',u,v),v)
            elif family==1:e=expr('s',expr('p',u,v),v)
            elif family==2:e=expr('o',expr('a',u,v),u)
            elif family==3:e=expr('o',expr('x',u,v),v)
            elif family==4:e=expr('s',v,expr('p',u,v))
            else:e=expr(rng.choice(list(OPS)).item(),expr(rng.choice(list(OPS)).item(),u,v),expr(rng.choice(list(OPS)).item(),u,v))
            if e in seen:continue
            seen.add(e)
            ds=tuple(dict.fromkeys((*descendants(e)[:-1],*leaves)));cheap=[n for n in ds if cost(n)<cost(e)]
            # Every direct descendant is retained. Random grammar-only binary
            # sample is stratified across structural costs.
            possible=sorted(set(expr(o,a,b) for o,a,b in itertools.product(OPS,ds,ds) if cost(expr(o,a,b))<cost(e)),key=repr)
            possible=[p for p in possible if p not in cheap]
            groups={k:[a for a in possible if cost(a)==k] for k in sorted(set(map(cost,possible)))}
            for k,g in groups.items():rng.shuffle(g)
            while len(cheap)<48 and any(groups.values()):
                for k,g in groups.items():
                    if g and len(cheap)<48:cheap.append(g.pop())
            ids=rng.choice(len(DOMAIN),44,replace=False)
            cases.append({'family':family,'expression':e,'candidates':cheap,'proposal_ids':ids[:12].tolist(),'heldout_ids':ids[12:].tolist(),'random_order':rng.permutation(len(cheap)).tolist()})
    return cases

def metrics(p,t):
    preds=p.argmax(1);marg=np.stack((p[:,4:].sum(1),p[:,[2,3,6,7]].sum(1),p[:,1::2].sum(1)),1)
    bits=(t[:,None]>>np.array([2,1,0]))&1
    return {'word_hits':int(np.sum(preds==t)), 'bit_hits':int(np.sum((marg>=.5)==bits)), 'nll_sum':float(-np.log(np.clip(p[np.arange(len(t)),t],1e-12,1)).sum()),'words':len(t)}
def test_rank(order,truth,costs,orig_cost):
    first=next((i for i,j in enumerate(order) if truth[j]),None)
    return {str(k):{'accepted':bool(first is not None and first<k),'checks':int(first+1 if first is not None and first<k else min(k,len(order))),
                   'saved':int(orig_cost-costs[order[first]]) if first is not None and first<k else 0} for k in BUDGETS}

def prepare(cases):
    out=[]
    for c in cases:
        e=c['expression'];cs=c['candidates'];costs=list(map(cost,cs));truth=[];bad=[]
        t=verify_values(e,DOMAIN);assert np.array_equal(t,ripple_word(e,DOMAIN))
        for cand in cs:
            q=verify_values(cand,DOMAIN);assert np.array_equal(q,ripple_word(cand,DOMAIN))
            ok,w=certify(e,cand,DOMAIN);truth.append(ok);bad.append(w)
        pids=c['proposal_ids'];xm=t[pids];samples=DOMAIN[pids]
        d=[np.mean(verify_values(cand,samples)!=xm) for cand in cs]
        orders={'size':sorted(range(len(cs)),key=lambda i:(costs[i],i)),
                'random':c['random_order'],
                'exact_sample':sorted(range(len(cs)),key=lambda i:(d[i],costs[i],i))}
        out.append(dict(truth=truth,counterexamples=bad,original_cost=cost(e),costs=costs,
                        rankers={n:test_rank(o,truth,costs,cost(e)) for n,o in orders.items()},
                        attainable=any(truth),heldout_labels=t[c['heldout_ids']].tolist()))
    return out

def evaluate(cases,prepared,k):
    allrows=[];t0=time.perf_counter()
    for ci,(c,ver) in enumerate(zip(cases,prepared)):
        e=c['expression'];cs=c['candidates'];px=DOMAIN[c['proposal_ids']];hx=DOMAIN[c['heldout_ids']]
        t=np.array(ver['heldout_labels']);row={'case':ci,'family':c['family']}
        for name,f in [('dependency',factor_marginals),('independent',independent_marginals)]:
            st={};tm=time.perf_counter()
            try:
                base=f(e,px,k,stats=st) if name=='dependency' else f(e,px,k)
                pred=f(e,hx,k)
                ds=[];refused=0
                for cand in cs:
                    try:
                        p=f(cand,px,k);ds.append(float(.5*np.abs(base-p).sum(1).mean()))
                    except OverflowError:ds.append(float('inf'));refused+=1
                order=sorted([i for i,d in enumerate(ds) if np.isfinite(d)],key=lambda i:(ds[i],ver['costs'][i],i))
                res={'metrics':metrics(pred,t),'ranking':test_rank(order,ver['truth'],ver['costs'],ver['original_cost']),
                     'order':order,'distance':[d if np.isfinite(d) else None for d in ds],'refused_candidates':refused}
            except OverflowError:res={'refused_original':True}
            row[name]={**res,**st,'seconds':time.perf_counter()-tm}
        allrows.append(row)
    return allrows,time.perf_counter()-t0

def summarize(rows,field=None):
    if field:rows=[r[field] for r in rows if 'ranking' in r[field]]
    ranking_key='ranking' if field else 'rankers'
    if not field:
        return {name:{b:{v:sum(r['rankers'][name][b][v] for r in rows) for v in ('accepted','checks','saved')} for b in map(str,BUDGETS)} for name in ('size','random','exact_sample')}
    m={k:sum(r['metrics'][k] for r in rows) for k in ('words','word_hits','bit_hits','nll_sum')}
    m.update(word_accuracy=m['word_hits']/m['words'],bit_accuracy=m['bit_hits']/(3*m['words']),nll=m['nll_sum']/m['words'])
    return {'admitted':len(rows),'metrics':m,'ranking':{b:{v:sum(r['ranking'][b][v] for r in rows) for v in ('accepted','checks','saved')} for b in map(str,BUDGETS)},'seconds':sum(r['seconds'] for r in rows)}

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    cases=generate();prepared=prepare(cases)
    h=hashlib.sha256(json.dumps(cases,separators=(',',':')).encode()).hexdigest()
    results={'scope':'synthetic finite expression DAG, frozen neural checkpoints, no answer leakage to learned proposals',
             'seed':SEED,'dataset_sha256':h,'cases':cases,'verification':prepared,'controls':summarize(prepared),
             'attainable_cases':sum(p['attainable'] for p in prepared),'total_candidates':sum(len(c['candidates']) for c in cases),'verified_true_candidates':sum(sum(p['truth']) for p in prepared),'panels':[]}
    print('DATA',h,'attainable',results['attainable_cases'],'total candidates',results['total_candidates'],'positive',results['verified_true_candidates'],'controls',results['controls'],flush=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in range(2):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};results['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256']
            m=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
            m.w=dict(np.load(w,allow_pickle=False));t,k=kernel(m)
            assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
            rows,elapsed=evaluate(cases,prepared,k)
            summary={f:summarize(rows,f) for f in ('dependency','independent')}
            panel['arms'].append({'arm':arm['arm'],'weight_path':str(w.relative_to(ROOT)),'weight_sha256':sha(w),'kernel_sha256':arm['kernel_sha256'],'elapsed':elapsed,'summary':summary,'rows':rows})
            print('ARM',i,arm['arm'],summary,flush=True)
            a.out.write_bytes(gzip.compress(json.dumps(results,separators=(',',':'),allow_nan=False).encode(),mtime=0))
if __name__=='__main__':main()
