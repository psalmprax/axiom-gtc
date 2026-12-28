"""Grow a matched feature dictionary, learn it, prune to compact slots, retrain.

All candidates share the same warm R6 checkpoint, 800 updates and training
schedule. Expansion and pruning are training-only; validation selects the
compact checkpoint. Distill the learned feature outputs rather than selecting
on a noisy initial gradient. Matched classical and product controls.
"""
from pathlib import Path
import argparse,hashlib,json,time,math,random,itertools
import numpy as np
from scipy.special import erf
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer,AdamW
from axiom_gtc.coherent_amplitude_phase_r33 import ChunkedDictionaryFeatures,AugmentedPhaseFeatures
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from axiom_gtc.continuum_causal_head import frozen_trunk
from benchmark_r33_coherent_residual import (LIB,base_engine,dictionary,omp_select,evaluate,sha,ROOT)
from benchmark_r4_hybrid_lifetime import data,blocks
ARMS=('quantum','product','classical','mixed','learned-gelu')
def expanded_keys(arm,config,seed):
    q,c,ce=dictionary()
    if arm=='mixed':
        pool=tuple(('q',v) for v in q)+tuple(('c',v) for v in c)
        first=tuple((k,tuple(v)) for k,v in config['selected'])
    else:
        pool=q if arm in ('quantum','product') else ce;first=tuple(tuple(v) for v in config['selected'])
    remain=[x for x in pool if x not in first];rng=np.random.default_rng(seed+815)
    return first+tuple(remain[i] for i in rng.choice(len(remain),96-len(first),replace=False))
def make_engine(arm,keys,edges):
    if arm=='learned-gelu':return base_engine()
    mode={'quantum':'entangled','product':'product','classical':'classical','mixed':'mixed'}[arm]
    return AugmentedPhaseFeatures(base_engine(),ChunkedDictionaryFeatures(keys,edges=edges,mode=mode,library=LIB))
def prepare(w,arm,discovery,seed):
    d={k:v.copy() for k,v in w.items()}
    if arm=='learned-gelu':
        rng=np.random.default_rng(seed+172);d['block2.ffn.residual.weight']=rng.uniform(-1/math.sqrt(8),1/math.sqrt(8),(75,8));d['block2.ffn.residual.bias']=np.zeros(75);keys=tuple(range(75));edges=()
    else:
        config=discovery[arm];edges=tuple(tuple(v) for v in config['edges']);keys=expanded_keys(arm,config,seed)
    d['block2.ffn.output.weight']=np.concatenate((d['block2.ffn.output.weight'],np.zeros((32,len(keys)))),axis=1)
    return AnalyticTransformer(d,make_engine(arm,keys,edges)),keys,edges
def prune(model,keys,edges,arm,ds,seed):
    # Approximate learned expanded residual output on independent randomly
    # sampled training rows. No target labels needed for this distillation.
    tx=ds[0][0];rng=np.random.default_rng(seed+792);idx=rng.choice(len(tx)-1,256,replace=False);m=FrozenCausalModel.__new__(FrozenCausalModel);m.w=model.w
    zs=[]
    for i in range(0,len(idx),32):_,z=frozen_trunk(m,tx[idx[i:i+32]]);zs.append(z.reshape(-1,32))
    z=np.concatenate(zs);w=model.w;h=np.tanh(z@w['block2.ffn.input.weight'].T+w['block2.ffn.input.bias']);theta=w['block2.ffn.circuit.theta']
    if arm=='learned-gelu':
        B=np.concatenate([model.engine.features(h[i:i+1024],theta) for i in range(0,len(h),1024)]);pre=h@w['block2.ffn.residual.weight'].T+w['block2.ffn.residual.bias'];F=pre*.5*(1+erf(pre/math.sqrt(2)));k=18
    else:
        combined=np.concatenate([model.engine.features(h[i:i+1024],theta) for i in range(0,len(h),1024)]);B,F=combined[:,:23],combined[:,23:];k=23
    target=F@w['block2.ffn.output.weight'][:,23:].T
    train=np.arange(192*24);hold=np.arange(192*24,len(h));selected,score=omp_select(F,B,target,train,hold,k=k)
    # Refit both existing and retained output channels to reproduce expanded
    # model's entire FFN output on training tokens only.
    old=np.concatenate((B,F),axis=1)@w['block2.ffn.output.weight'].T+w['block2.ffn.output.bias'];X=np.concatenate((B,F[:,selected],np.ones((len(B),1))),axis=1)
    coef=np.linalg.lstsq(X[train],old[train],rcond=1e-8)[0];mse=float(np.mean((X[hold]@coef-old[hold])**2));old_power=float(np.mean(old[hold]**2))
    w['block2.ffn.output.weight']=coef[:-1].T;w['block2.ffn.output.bias']=coef[-1]
    if arm=='learned-gelu':
        w['block2.ffn.residual.weight']=w['block2.ffn.residual.weight'][list(selected)];w['block2.ffn.residual.bias']=w['block2.ffn.residual.bias'][list(selected)]
    newkeys=tuple(keys[i] for i in selected);model.engine=make_engine(arm,newkeys,edges)
    return model,newkeys,dict(selected_indices=selected,train_fold_score=score,hold_output_mse=mse,hold_output_relative_mse=mse/max(old_power,1e-30),rows=len(h))
def run(model,keys,edges,arm,ds,indices,steps,seed,path):
    x,y,m=ds[0];opt=AdamW(model.w);total=0.;hist=[];best=None;half=steps//2;before_params=sum(v.size for v in model.w.values());tic0=time.perf_counter();pruning=None;recent=[]
    for step,idx in enumerate(indices,1):
        tic=time.perf_counter();loss,g=model.loss_grad(x[idx],y[idx],m[idx]);lr=.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/steps))/2);opt.update(model.w,g,lr);total+=time.perf_counter()-tic;recent.append(loss)
        if step%100==0 or step==steps:
            val,_=evaluate(model,ds[1]);hist.append(dict(update=step,stage='expanded' if step<=half else 'compact',train_seconds=total,validation=val,mean_train_nll=float(np.mean(recent[-100:]))))
            if step>half and (best is None or val['nll']<best[0]):best=(val['nll'],step,{k:v.copy() for k,v in model.w.items()})
        if step==half:
            expval=hist[-1]['validation'];tic=time.perf_counter();model,keys,pruning=prune(model,keys,edges,arm,ds,seed);pruning['seconds']=time.perf_counter()-tic
            opt=AdamW(model.w);val,_=evaluate(model,ds[1]);hist.append(dict(update=step,stage='post-prune',validation=val,train_seconds=total));best=(val['nll'],step,{k:v.copy() for k,v in model.w.items()})
            print('PRUNE',arm,round(expval['perplexity'],5),round(val['perplexity'],5),'fold',round(pruning['hold_output_relative_mse'],5),flush=True)
    model.w=best[2];val,_=evaluate(model,ds[1]);test,_=evaluate(model,ds[2]);np.savez_compressed(path,**model.w)
    print('ADAPT_RESULT',arm,best[1],round(val['perplexity'],6),round(test['perplexity'],6),round(total,2),flush=True)
    return dict(arm=arm,best_update=best[1],params=sum(v.size for v in model.w.values()),expanded_params=before_params,keys=keys,edges=edges,pruning=pruning,training_seconds=total,validation=val,test=test,history=hist,weights_file=path.name,weight_sha256=sha(path))
def main():
    q=argparse.ArgumentParser();q.add_argument('--discovery',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--steps',type=int,default=800);q.add_argument('--arms',default=','.join(ARMS));a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    parts,bounds=data();ds=[blocks(v) for v in parts];old=json.loads(a.discovery.read_text())['rows'];rows=[]
    for panel in old:
        folder=panel['folder'];seed=panel['seed'];print('ADAPT_PANEL',folder,flush=True)
        path=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz';w={k:v.astype(float) for k,v in np.load(path,allow_pickle=False).items()};disc=panel['discovery']
        rng=np.random.default_rng(seed+100);indices=[];buf=np.empty(0,dtype=int);n=len(ds[0][0])-1
        for step in range(a.steps):
            if len(buf)<16:buf=np.concatenate((buf,rng.permutation(n)))
            indices.append(buf[:16].copy());buf=buf[16:]
        row=dict(folder=folder,seed=seed,arms=[],source_sha256=sha(path));rows.append(row)
        for arm in a.arms.split(','):
            model,keys,edges=prepare(w,arm,disc,seed)
            row['arms'].append(run(model,keys,edges,arm,ds,indices,a.steps,seed,a.out/f'{folder}-{arm}.npz'))
            (a.out/'receipt.json').write_text(json.dumps({'scope':'full-model warm grow/prune/retrain; 96 dictionary channels or 75 GELU expansion; training-only output distillation to 23 channels or 18 GELU; same 800 updates; held-out regression, not blind','steps':a.steps,'rows':rows},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
