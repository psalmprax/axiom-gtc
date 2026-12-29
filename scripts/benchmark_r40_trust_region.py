"""Proof-gradient conflict projection with multi-domain rollback."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.r40_proof_gradient import probability_kernel,kernel_vjp,dag_nll_gradient,ProofVJPTransformer
from axiom_gtc.r38_dependency_geometry import verify_values,ripple_word
from benchmark_r40_proof_gradient import model_logits,logit_gradient,check_full_vjp
from benchmark_r39_proof_training import generate,dh,assess
from benchmark_r37_stem_composition import ROOT,from_common,sha,arrays
from benchmark_r37_stem_learned_composition import primitive_rows,primitive_inputs

def dot(a,b):return sum(float(np.sum(v*b[k])) for k,v in a.items())
def run(model,train,vals,hold,mode,seed,out):
    x=primitive_inputs();y=arrays(primitive_rows())[1][:,-1]-1;rng=np.random.default_rng(seed)
    original={k:v.copy() for k,v in model.w.items()};q,k=probability_kernel(model_logits(model,x));best=[assess(v,k) for v in vals];initial=[x.copy() for x in best]
    audit=[];sample_ids=[];accepted=0;start=time.perf_counter();conflicts=0;min_dot=float('inf')
    for block in range(4):
        saved={key:v.copy() for key,v in model.w.items()};step_metrics=[]
        for _ in range(3):
            z=model_logits(model,x);q,k=probability_kernel(z);primitive_nll=float(-np.log(np.clip(np.where(y,q.ravel(),1-q.ravel()),1e-12,1)).mean())
            d_primitive=(q.ravel()-y)/len(y);ids=rng.choice(len(train),6,replace=False);loss=0.;gk=np.zeros_like(k);weight=0.;chosen=[]
            for j in ids:
                e,xx=train[j];ix=rng.choice(len(xx),8,replace=False);xs=xx[ix];t=verify_values(e,xs);assert np.array_equal(t,ripple_word(e,xs))
                _,_,p=dag_nll_gradient(e,xs,t,k);bad=p.argmax(1)!=t
                for flag,w in ((bad,1.),(~bad,.1)):
                    if flag.any():
                        l,g,_=dag_nll_gradient(e,xs[flag],t[flag],k);loss+=w*l;gk+=w*g;weight+=w*sum(flag)
                chosen.append([int(j),ix.tolist()])
            sample_ids.append(chosen);dp=kernel_vjp(q,k,gk/weight).ravel()
            gp=logit_gradient(model,x,d_primitive);gq=logit_gradient(model,x,dp);cross=dot(gp,gq);p2=dot(gp,gp)
            alpha=max(0.,-cross/max(p2,1e-30));conflicts+=int(cross<0)
            combined={key:gq[key]+(alpha+.25)*gp[key] for key in gp};certificate=dot(gp,combined)
            assert certificate>=.25*p2-1e-10
            min_dot=min(min_dot,certificate)
            grad=gp if mode=='primitive' else combined;norm=np.sqrt(dot(grad,grad));lr=.0005/max(1.,norm)
            for key in model.w:model.w[key]-=lr*grad[key]
            step_metrics.append({'primitive_nll':primitive_nll,'weighted_proof_nll':loss/weight,'conflict_dot':cross,'projection_alpha':alpha,'certificate_dot':certificate,'gradient_norm':float(norm)})
        q,k=probability_kernel(model_logits(model,x));candidate=[assess(v,k) for v in vals]
        admit=all(a['word_hits']>=b['word_hits'] and a['nll']<=b['nll']+1e-12 for a,b in zip(candidate,best)) and any(a['word_hits']>b['word_hits'] or a['nll']<b['nll']-1e-12 for a,b in zip(candidate,best))
        if admit:best=candidate;accepted+=3
        else:model.w=saved
        audit.append({'block':block,'accepted':bool(admit),'candidate':candidate,'retained':best.copy(),'steps':step_metrics})
    q,k=probability_kernel(model_logits(model,x));after=assess(hold,k);final={key:v.copy() for key,v in model.w.items()}
    np.savez_compressed(out,**final);weight_sha=sha(out);assert all(np.array_equal(v,np.load(out,allow_pickle=False)[key]) for key,v in final.items())
    model.w=original;q0,k0=probability_kernel(model_logits(model,x));before=assess(hold,k0);model.w=final
    return {'mode':mode,'weights_file':out.name,'weights_sha256':weight_sha,'kernel_sha256':hashlib.sha256(k.astype('<f8').tobytes()).hexdigest(),'sample_sha256':hashlib.sha256(json.dumps(sample_ids,separators=(',',':')).encode()).hexdigest(),
            'attempted_updates':12,'accepted_updates':accepted,'primitive_presentations':12*len(x),'gradient_conflicts':conflicts,'minimum_projected_dot':min_dot,'validation_initial':initial,'validation_final':best,
            'before':before,'after':after,'audit':audit,'elapsed':time.perf_counter()-start}
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);q.add_argument('--panels',default='0,1');a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    raw=generate(40004);train=[r for i,r in enumerate(raw) if i%8<6];v1=[r for i,r in enumerate(raw) if i%8>=6];v2=[r for i,r in enumerate(generate(40005,True)) if i%8<2];hold=generate(40006,True)
    ss=[{e for e,x in r} for r in (train,v1,v2,hold)];assert all(not a&b for i,a in enumerate(ss) for b in ss[i+1:])
    result={'train_sha256':dh(train),'val_sha256':[dh(v1),dh(v2)],'holdout_sha256':dh(hold),'panels':[]}
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    for i in map(int,a.panels.split(',')):
        source=ROOT/'benchmarks/r37_stem'/f'common-composed{i}';r=json.loads((source/'receipt.json').read_text())['rows'][0];prior=json.loads((ROOT/'benchmarks/r39_stem'/f'guarded-{i}.json').read_text())['panels'][0]
        panel={'panel':i,'arms':[]};result['panels'].append(panel)
        for arm in r['arms']:
            p=next(x for x in prior['arms'] if x['arm']==arm['arm']);ref=next(m for m in p['modes'] if m['mode']=='uniform');w=ROOT/'benchmarks/r39_stem'/ref['weights_file'];assert sha(w)==ref['weights_sha256']
            rr={'arm':arm['arm'],'source_sha256':sha(w),'modes':[]};panel['arms'].append(rr)
            for mode in ('primitive','proof'):
                base=from_common(master['rows'][i],arm['arm'],r['discovery'])[0];m=ProofVJPTransformer(dict(np.load(w,allow_pickle=False)),base.engine)
                res=run(m,train,[v1,v2],hold,mode,40070+i,a.out/f'trust-panel{i}-{arm["arm"]}-{mode}.npz');rr['modes'].append(res)
                print(i,arm['arm'],mode,res['accepted_updates'],res['gradient_conflicts'],res['before']['word_accuracy'],res['after']['word_accuracy'],res['before']['nll'],res['after']['nll'],res['elapsed'],flush=True)
                (a.out/f'trust-{a.panels.replace(",","-")}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
