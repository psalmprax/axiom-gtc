"""Train signed entangling strengths from identical product-state starts."""
from pathlib import Path
import argparse,json,time,math
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer,AdamW
from axiom_gtc.coherent_amplitude_phase_r33 import AdaptiveCoherenceFeatures,AdaptiveAugmentedPhase
from benchmark_r33_coherent_residual import LIB,base_engine,evaluate,sha,ROOT
from benchmark_r4_hybrid_lifetime import data,blocks
def make(w,config,mode):
    d={k:v.copy() for k,v in w.items()};d['block2.ffn.coherence']=np.zeros(8);d['block2.ffn.output.weight']=np.concatenate((d['block2.ffn.output.weight'],np.zeros((32,23))),axis=1)
    obs=tuple(tuple(v) for v in config['selected']);edges=tuple(tuple(v) for v in config['edges']);feat=AdaptiveCoherenceFeatures(obs,edges,library=LIB,mode=mode)
    return AnalyticTransformer(d,AdaptiveAugmentedPhase(base_engine(),feat))
def main():
    q=argparse.ArgumentParser();q.add_argument('--discovery',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--steps',type=int,default=800);a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ds=[blocks(v) for v in data()[0]];panels=json.loads(a.discovery.read_text())['rows'];rows=[]
    for panel in panels:
        folder=panel['folder'];seed=panel['seed'];path=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz';w={k:v.astype(float) for k,v in np.load(path,allow_pickle=False).items()};cfg=panel['discovery']['product']
        row=dict(folder=folder,source_sha256=sha(path),config=cfg,arms=[]);rows.append(row);rng=np.random.default_rng(seed+100);indices=[];buf=np.empty(0,dtype=int);n=len(ds[0][0])-1
        for step in range(a.steps):
            if len(buf)<16:buf=np.concatenate((buf,rng.permutation(n)))
            indices.append(buf[:16].copy());buf=buf[16:]
        start=make(w,cfg,'adaptive-local');startlog=start.forward(ds[1][0][:16])
        for mode in ('adaptive-entangled','adaptive-local'):
            model=make(w,cfg,mode);assert np.max(abs(startlog-model.forward(ds[1][0][:16])))<1e-12
            opt=AdamW(model.w);val,_=evaluate(model,ds[1]);hist=[dict(update=0,train_seconds=0,validation=val)];best=(val['nll'],0,{k:v.copy() for k,v in model.w.items()});total=0.;recent=[];x,y,m=ds[0]
            for step,idx in enumerate(indices,1):
                t=time.perf_counter();loss,g=model.loss_grad(x[idx],y[idx],m[idx]);lr=.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/a.steps))/2);opt.update(model.w,g,lr);total+=time.perf_counter()-t;recent.append(loss)
                if step%100==0 or step==a.steps:
                    val,_=evaluate(model,ds[1]);hist.append(dict(update=step,train_seconds=total,validation=val,mean_train_nll=float(np.mean(recent[-100:])),strength=np.tanh(model.w['block2.ffn.coherence']).tolist()))
                    if val['nll']<best[0]:best=(val['nll'],step,{k:v.copy() for k,v in model.w.items()})
            model.w=best[2];val,_=evaluate(model,ds[1]);test,_=evaluate(model,ds[2]);out=a.out/f'{folder}-{mode}.npz';np.savez_compressed(out,**model.w)
            row['arms'].append(dict(arm=mode,params=sum(v.size for v in model.w.values()),best_update=best[1],train_seconds=total,validation=val,test=test,history=hist,strength=np.tanh(model.w['block2.ffn.coherence']).tolist(),weights_file=out.name,weight_sha256=sha(out)))
            (a.out/'receipt.json').write_text(json.dumps({'scope':'full-model learned ZZ strength vs matched local-only phase scaling; same product-state start, readouts, parameters, training and validation selection','steps':a.steps,'rows':rows},indent=2,allow_nan=False)+'\n');print(folder,mode,best[1],round(val['perplexity'],5),round(test['perplexity'],5),'strength',np.tanh(model.w['block2.ffn.coherence']),flush=True)
if __name__=='__main__':main()
