"""Verifier-counterexample curriculum for actual archived hybrid models."""
import argparse,gzip,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r38_dependency_geometry import *
from axiom_gtc.analytic_transformer_r33 import AdamW
from benchmark_r37_stem_composition import ROOT,from_common,sha,arrays,BATCH
from benchmark_r37_stem_learned_composition import kernel,primitive_rows
from benchmark_r38_dependency_geometry import metrics

def generate(seed,heldout=False):
    rng=np.random.default_rng(seed);dom=np.array(list(itertools.product(range(8),repeat=4)),dtype=np.int64)
    x,y,z,t=map(var,range(4));rows=[]
    for f in range(6):
        for j in range(8):
            u=x
            for i in range(5 if not heldout else 7):
                u=expr(rng.choice(list(OPS)).item(),u,(y,z,t,x,z,y,t)[i])
            v=expr(rng.choice(list(OPS)).item(),y,expr(rng.choice(list(OPS)).item(),z,t))
            w=expr(rng.choice(list(OPS)).item(),x,t)
            if not heldout:
                options=(expr('x',expr('x',u,v),v),expr('s',expr('p',u,v),v),expr('o',expr('a',u,v),u),
                         expr('s',v,expr('p',u,v)),expr('a',expr('x',u,w),expr('x',v,w)),expr('n',expr('p',u,v),expr('o',v,w)))
            else:
                options=(expr('x',expr('p',u,v),expr('p',v,u)),expr('p',expr('s',u,v),expr('s',v,w)),
                         expr('o',expr('a',u,v),expr('a',u,expr('o',v,w))),expr('n',expr('x',u,v),expr('x',v,u)),
                         expr('p',expr('a',u,v),expr('o',u,w)),expr('s',expr('n',u,v),expr('p',v,w)))
            e=options[f];xs=dom[rng.choice(len(dom),32 if heldout else 24,replace=False)]
            rows.append((e,xs))
    assert len({e for e,x in rows})==48
    return rows

def dh(rows):
    return hashlib.sha256(json.dumps([(e,x.tolist()) for e,x in rows],separators=(',',':')).encode()).hexdigest()

def assess(rows,k,collect=None,table=None):
    total={'words':0,'word_hits':0,'bit_hits':0,'nll_sum':0.};wrong=0
    counts=np.zeros(len(primitive_rows()),float)
    index={(o,a,b,j):i for i,(o,_,a,b,_,j) in enumerate(primitive_rows())}
    for e,xs in rows:
        t=verify_values(e,xs);assert np.array_equal(t,ripple_word(e,xs))
        p=factor_marginals(e,xs,k);m=metrics(p,t)
        for key in total:total[key]+=m[key]
        miss=p.argmax(1)!=t;wrong+=int(miss.sum())
        if collect and miss.any():
            sub=xs[miss]
            for node in descendants(e):
                if node[0] not in OPS:continue
                op,l,r=node;left=verify_values(l,sub);right=verify_values(r,sub);res=verify_values(node,sub)
                assert np.array_equal(res,ripple_word(node,sub))
                for a,b,v in zip(left,right,res):
                    for j in range(3):counts[index[op,int(a),int(b),j]]+=1
    total.update(word_accuracy=total['word_hits']/total['words'],bit_accuracy=total['bit_hits']/(3*total['words']),nll=total['nll_sum']/total['words'])
    if collect:
        tr=arrays(primitive_rows())[1][:,-1]-1;prob=np.where(tr,table.ravel(),1-table.ravel())
        weights=counts*(-np.log(np.clip(prob,1e-12,1)));return total,weights,counts
    return total

def run(model,train,hold,mode,seed,out):
    tx,ty,tm=arrays(primitive_rows());rng=np.random.default_rng(seed);hard_rng=np.random.default_rng(seed+80000)
    t,k=kernel(model);before=assess(hold,k);opt=AdamW(model.w);audit=[];idx=[];start=time.perf_counter()
    for step in range(300):
        if step%50==0:
            t,k=kernel(model);m,weights,counts=assess(train,k,True,t)
            audit.append({'step':step,'train_metrics':m,'trace_hits':int(counts.sum()),'hard_rows':int(np.sum(weights>0)),
                'counts_sha256':hashlib.sha256(counts.astype('<f8').tobytes()).hexdigest(),'weight_sha256':hashlib.sha256(weights.astype('<f8').tobytes()).hexdigest()})
            if weights.sum()>0:weights/=weights.sum()
            else:weights[:]=1/len(weights)
        ids=rng.choice(len(tx),BATCH,replace=True)
        sampled=hard_rng.choice(len(tx),BATCH//2,replace=True,p=weights)
        if mode=='feedback':ids[BATCH//2:]=sampled
        idx.append(ids.copy());loss,g=model.loss_grad(tx[ids],ty[ids],tm[ids]);opt.update(model.w,g,.0007)
    t,k=kernel(model);after=assess(hold,k);tr=assess(train,k)
    np.savez_compressed(out,**model.w);weight_sha=sha(out)
    clone=dict(np.load(out,allow_pickle=False));assert all(np.array_equal(clone[key],v) for key,v in model.w.items())
    return {'mode':mode,'weights_file':out.name,'weights_sha256':weight_sha,'kernel_sha256':hashlib.sha256(t.astype('<f8').tobytes()).hexdigest(),
           'sample_sha256':hashlib.sha256(np.array(idx).astype('<i8').tobytes()).hexdigest(),'updates':300,'target_presentations':300*BATCH,'params':sum(v.size for v in model.w.values()),
           'before':before,'after':after,'train_after':tr,'audit':audit,'elapsed':time.perf_counter()-start}

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panels',default='0,1');a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    train=generate(39001);hold=generate(39002,True);assert not {e for e,x in train}&{e for e,x in hold}
    result={'train_sha256':dh(train),'holdout_sha256':dh(hold),'train_expressions':len(train),'heldout_expressions':len(hold),'panels':[]}
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in map(int,a.panels.split(',')):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            w=source/arm['weights_file'];assert sha(w)==arm['weight_sha256'];rr={'arm':arm['arm'],'source_sha256':sha(w),'modes':[]};panel['arms'].append(rr)
            for mode in ('uniform','feedback'):
                model=from_common(master['rows'][i],arm['arm'],r['discovery'])[0]
                model.w=dict(np.load(w,allow_pickle=False));t,k=kernel(model);assert hashlib.sha256(t.astype('<f8').tobytes()).hexdigest()==arm['kernel_sha256']
                res=run(model,train,hold,mode,39040+i,a.out/f'panel{i}-{arm["arm"]}-{mode}.npz');rr['modes'].append(res)
                print('ARM',i,arm['arm'],mode,res['before']['word_accuracy'],res['after']['word_accuracy'],res['after']['bit_accuracy'],res['after']['nll'],res['elapsed'],flush=True)
                (a.out/f'training-{a.panels.replace(",","-")}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
