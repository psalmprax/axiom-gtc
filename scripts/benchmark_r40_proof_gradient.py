"""Actual full-model direct proof-likelihood optimization with rollback."""
import argparse,copy,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AdamW
from axiom_gtc.r40_proof_gradient import probability_kernel,kernel_vjp,dag_nll_gradient,ProofVJPTransformer
from axiom_gtc.r38_dependency_geometry import verify_values,ripple_word
from benchmark_r39_proof_training import generate,dh,assess
from benchmark_r37_stem_composition import ROOT,from_common,sha,arrays,BATCH
from benchmark_r37_stem_learned_composition import primitive_rows,primitive_inputs

def logits(model,x):
    return np.concatenate([model.forward(x[i:i+BATCH])[:,-1,2]-model.forward(x[i:i+BATCH])[:,-1,1] for i in range(0,len(x),BATCH)])
def model_logits(model,x):
    batches=[model.forward(x[i:i+BATCH])[:,-1,1:3] for i in range(0,len(x),BATCH)]
    l=np.concatenate(batches);return l[:,1]-l[:,0]
def logit_gradient(model,x,d):
    total={k:np.zeros_like(v) for k,v in model.w.items()}
    for i in range(0,len(x),BATCH):
        log,cache=model.forward(x[i:i+BATCH],True);g=np.zeros_like(log);v=d[i:i+BATCH]
        g[:,-1,1]=-v;g[:,-1,2]=v
        gg=model.backprop_logits(cache,g)
        for k in total:total[k]+=gg[k]
    return total
def check_full_vjp(model,x):
    rng=np.random.default_rng(40011);z=model.forward(x[:4]);d=np.zeros_like(z);d[:,-1,2]=rng.normal(size=4);d[:,-1,1]=-d[:,-1,2]
    _,cache=model.forward(x[:4],True);g=model.backprop_logits(cache,d)
    key='block2.ffn.input.weight';direction=rng.normal(size=model.w[key].shape);direction/=np.linalg.norm(direction);w=model.w[key].copy()
    try:
        model.w[key][:]=w+1e-5*direction;hi=float(np.sum(model.forward(x[:4])*d))
        model.w[key][:]=w-1e-5*direction;lo=float(np.sum(model.forward(x[:4])*d))
    finally:model.w[key][:]=w
    err=abs((hi-lo)/2e-5-np.sum(g[key]*direction));assert err<1e-7
    return err

def run(model,train,val,hold,mode,seed,out):
    x=primitive_inputs();y=arrays(primitive_rows())[1][:,-1]-1;opt=AdamW(model.w)
    rng=np.random.default_rng(seed);original={k:v.copy() for k,v in model.w.items()};vjp_err=check_full_vjp(model,x)
    q,k=probability_kernel(model_logits(model,x));best=assess(val,k);initial=best.copy();audit=[];sample_ids=[];accepted=0;start=time.perf_counter()
    for block in range(6):
        saved={key:v.copy() for key,v in model.w.items()};m0=copy.deepcopy(opt.m);v0=copy.deepcopy(opt.v);step0=opt.step
        step_metrics=[]
        for _ in range(3):
            z=model_logits(model,x);assert np.max(abs(z))<40;q,k=probability_kernel(z);primitive_nll=float(-np.log(np.clip(np.where(y,q.ravel(),1-q.ravel()),1e-12,1)).mean())
            d_primitive=(q.ravel()-y)/len(y)
            ids=rng.choice(len(train),6,replace=False);loss=0.;gk=np.zeros_like(k);n=0;chosen=[]
            for j in ids:
                e,xx=train[j];ix=rng.choice(len(xx),8,replace=False);xs=xx[ix];t=verify_values(e,xs);assert np.array_equal(t,ripple_word(e,xs))
                l,g,p=dag_nll_gradient(e,xs,t,k);loss+=l;gk+=g;n+=len(xs);chosen.append([int(j),ix.tolist()])
            sample_ids.append(chosen)
            d_proof=kernel_vjp(q,k,gk/n).ravel()
            d=d_primitive if mode=='primitive' else d_proof+0.25*d_primitive
            grad=logit_gradient(model,x,d);norm=opt.update(model.w,grad,.00005)
            step_metrics.append({'primitive_nll':primitive_nll,'proof_nll':loss/n,'gradient_norm':float(norm)})
        q,k=probability_kernel(model_logits(model,x));criteria=assess(val,k);admit=criteria['word_hits']>=best['word_hits'] and criteria['nll']<best['nll']-1e-12
        if admit:best=criteria;accepted+=3
        else:model.w=saved;opt.m=m0;opt.v=v0;opt.step=step0
        audit.append({'block':block,'accepted':bool(admit),'candidate':criteria,'retained':best.copy(),'steps':step_metrics})
    q,k=probability_kernel(model_logits(model,x));after=assess(hold,k);final={key:v.copy() for key,v in model.w.items()}
    np.savez_compressed(out,**final);weight_sha=sha(out)
    assert all(np.array_equal(v,np.load(out,allow_pickle=False)[key]) for key,v in final.items())
    model.w=original;q0,k0=probability_kernel(model_logits(model,x));before=assess(hold,k0);model.w=final
    return {'mode':mode,'weights_file':out.name,'weights_sha256':weight_sha,'kernel_sha256':hashlib.sha256(k.astype('<f8').tobytes()).hexdigest(),
            'sample_sha256':hashlib.sha256(json.dumps(sample_ids,separators=(',',':')).encode()).hexdigest(),'sample_ids':sample_ids,'attempted_updates':18,'accepted_updates':accepted,'primitive_presentations':18*len(x),'vjp_finite_difference_error':vjp_err,
            'params':sum(v.size for v in model.w.values()),'validation_initial':initial,'validation_final':best,'before':before,'after':after,'audit':audit,'elapsed':time.perf_counter()-start}

def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panels',default='0,1');a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    raw=generate(40001);train=[r for i,r in enumerate(raw) if i%8<6];val=[r for i,r in enumerate(raw) if i%8>=6];hold=generate(40002,True)
    assert not {e for e,x in train}&{e for e,x in val+hold} and not {e for e,x in val}&{e for e,x in hold}
    result={'train_sha256':dh(train),'val_sha256':dh(val),'holdout_sha256':dh(hold),'train_expressions':len(train),'validation_expressions':len(val),'heldout_expressions':len(hold),'panels':[]}
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in map(int,a.panels.split(',')):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0]
        prior=json.loads((ROOT/'benchmarks/r39_stem'/f'guarded-{i}.json').read_text())['panels'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            p=next(x for x in prior['arms'] if x['arm']==arm['arm']);ref=next(m for m in p['modes'] if m['mode']=='uniform')
            w=ROOT/'benchmarks/r39_stem'/ref['weights_file'];assert sha(w)==ref['weights_sha256'];rr={'arm':arm['arm'],'source_sha256':sha(w),'modes':[]};panel['arms'].append(rr)
            for mode in ('primitive','proof'):
                base=from_common(master['rows'][i],arm['arm'],r['discovery'])[0];model=ProofVJPTransformer(dict(np.load(w,allow_pickle=False)),base.engine)
                res=run(model,train,val,hold,mode,40040+i,a.out/f'panel{i}-{arm["arm"]}-{mode}.npz');rr['modes'].append(res)
                print('ARM',i,arm['arm'],mode,res['accepted_updates'],res['before']['word_accuracy'],res['after']['word_accuracy'],res['before']['nll'],res['after']['nll'],res['elapsed'],flush=True)
                (a.out/f'training-{a.panels.replace(",","-")}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
