"""Matched frozen-trunk retraining on the pinned original character corpus."""
import argparse,hashlib,json,math,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from axiom_gtc.continuum_causal_head import (ContinuumCausalModel, frozen_trunk, final_logits,
    make_engine, init_head, validate_head, head_forward, loss_grad)
from benchmark_r4_hybrid_lifetime import data,blocks,forward,metrics,sha

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so'
ARMS=('phase','phase-fixed','product-ablation','classical-trig','ry','gelu','ry-warm')
FOLDERS=('qtransformer-checkpoints','qtransformer-native','qtransformer-sparse-second')
SEEDS=(692311,692312,692313)


def cache(model,part):
    tokens,y,m=blocks(part);xs=[];zs=[]
    for i in range(0,len(tokens),32):
        x,z=frozen_trunk(model,tokens[i:i+32]);xs.append(x);zs.append(z)
    x,z=np.concatenate(xs)[m],np.concatenate(zs)[m]
    return np.asarray(x,float),np.asarray(z,float),y[m]


def scores(model,mode,engine,w,d):
    x,z,target=d
    sums=correct=0
    for i in range(0,len(x),1024):
        rows=slice(i,i+1024)
        l=final_logits(model,x[rows]+head_forward(mode,engine,w,z[rows])[0])
        l-=l.max(1,keepdims=True)
        a=target[rows];sums+=float((np.log(np.exp(l).sum(1))-l[np.arange(len(a)),a]).sum())
        correct+=int((l.argmax(1)==a).sum())
    return {'nll':sums/len(x),'perplexity':math.exp(sums/len(x)),'accuracy':correct/len(x),'targets':len(x)}


def schedule(n,steps,batch,seed):
    rng=np.random.default_rng(seed);result=[];buffer=np.empty(0,dtype=int)
    for i in range(steps):
        if len(buffer)<batch:buffer=np.concatenate((buffer,rng.permutation(n)))
        result.append(buffer[:batch]);buffer=buffer[batch:]
    return result


def train(model,arm,seed,train_data,valid_data,test_data,indices,steps,out_path):
    mode='ry' if arm=='ry-warm' else arm
    engine=make_engine(mode,LIB)
    w=init_head(mode,seed,model,warm=(arm=='ry-warm'));validate_head(mode,w)
    m={k:np.zeros_like(v) for k,v in w.items()};v={k:np.zeros_like(a) for k,a in w.items()}
    history=[];best=None;training_time=0;losses=[]
    val=scores(model,mode,engine,w,valid_data);history.append(dict(update=0,validation=val))
    best=(val['nll'],0,{k:a.copy() for k,a in w.items()})
    x,z,y=train_data
    for step,idx in enumerate(indices,1):
        tic=time.perf_counter()
        loss,g=loss_grad(model,mode,engine,w,x[idx],z[idx],y[idx]);losses.append(loss)
        lr=.003 if arm!='ry-warm' else .001
        # Identical fresh-arm learning-rate schedule; warm incumbent receives
        # conservative fine-tuning, not forced to restart.
        lr*=.25+.75*(1+math.cos(math.pi*(step-1)/steps))/2
        for k in w:
            m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
            w[k]-=lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        training_time+=time.perf_counter()-tic
        if step%100==0 or step==steps:
            val=scores(model,mode,engine,w,valid_data)
            history.append(dict(update=step,validation=val,mean_train_nll=float(np.mean(losses[-100:]))))
            if val['nll']<best[0]:best=(val['nll'],step,{k:a.copy() for k,a in w.items()})
    w=best[2];val=scores(model,mode,engine,w,valid_data);test=scores(model,mode,engine,w,test_data)
    np.savez_compressed(out_path,mode=mode,source_sha256=sha(model.path),**w)
    print(arm,'best update',best[1],'val',round(val['perplexity'],5),'test',round(test['perplexity'],5),'time',round(training_time,3),flush=True)
    return dict(arm=arm,mode=mode,seed=seed,trainable_params=sum(p.size for p in w.values()),
        best_update=best[1],steps=steps,train_seconds=training_time,history=history,
        validation=val,test=test,weights_file=out_path.name,weights_sha256=sha(out_path))


def timing(model,tokens,repeats=5):
    vals=[];last=None
    for _ in range(repeats):
        last,t=forward(model,tokens);vals.append(t)
    return last,dict(median_s=statistics.median(vals),all_s=vals)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=600)
    p.add_argument('--batch',type=int,default=384);p.add_argument('--panels',type=int,default=3);args=p.parse_args()
    if args.steps<1 or args.batch<1 or args.batch>1024:raise ValueError('training bounds')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    parts,bounds=data();tx,ty,tm=blocks(parts[2]);rows=[]
    for folder,seed in list(zip(FOLDERS,SEEDS))[:args.panels]:
        print('PANEL',folder,flush=True)
        base=ROOT/'benchmarks/data'/folder
        h=next(base.glob('hybrid-matched-*.npz'));c=next(base.glob('classical-matched-*.npz'));ce=next(base.glob('classical-wall-*.npz'))
        model=FrozenCausalModel(h,'compiled-native')
        datasets=[cache(model,part) for part in parts]
        # Verify the trunk+old dense head reproduces the actual unmodified
        # checkpoint entry point before training any alternate readout.
        if not model.sparse:
            old=init_head('ry',seed,model,warm=True);eng=make_engine('ry');x,z=frozen_trunk(model,tx[:8])
            reconstructed=final_logits(model,x+head_forward('ry',eng,old,z.reshape(-1,32))[0].reshape(x.shape))
            err=float(np.max(abs(reconstructed-model(tx[:8]))))
            assert err<1e-10
        else:err=None
        indices=schedule(len(datasets[0][0]),args.steps,args.batch,seed+100)
        arms=[]
        for arm in ARMS:
            if model.sparse and arm=='ry-warm':continue
            arms.append(train(model,arm,seed,*datasets,indices,args.steps,out/f'{folder}-{arm}.npz'))
        # Evaluate every predeclared arm, test set never used to decide
        # training checkpoints or architecture. Original frozen controls.
        baseline={}
        for name,path,route in [('hybrid-frozen',h,'compiled-native'),('classical-frozen',c,'classical'),('classical-extended',ce,'classical')]:
            l,t=timing(FrozenCausalModel(path,route),tx)
            baseline[name]=dict(metrics=metrics(l,ty,tm),timing=t,sha256=sha(path))
        for arm in arms:
            replay=ContinuumCausalModel(h,out/arm['weights_file'],library=LIB)
            l,t=timing(replay,tx)
            result=metrics(l,ty,tm);assert abs(result['nll']-arm['test']['nll'])<1e-10
            arm.update(full_model_test=result,full_model_timing=t)
        row=dict(folder=folder,seed=seed,trunk_source_sha256=sha(h),trunk_reconstruction_error=err,sparse_source=model.sparse,
            arms=arms,baselines=baseline,training_targets=len(datasets[0][0]),presented_targets=args.steps*args.batch,
            trainable_trunk_params=0)
        rows.append(row)
        (out/'training-receipt.json').write_text(json.dumps(dict(scope='frozen actual character-Transformer trunk, final head only',
            splits=bounds,selection='minimum validation NLL at 100-step checkpoints including zero; no test selection',
            batch=args.batch,steps=args.steps,rows=rows),indent=2)+'\n')

if __name__=='__main__':main()
