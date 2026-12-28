"""Strong actual classical controls continuing the same 800-step schedule."""
from pathlib import Path
import argparse,json,time,math
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer,AdamW
from benchmark_r33_coherent_residual import ROOT,evaluate,sha
from benchmark_r4_hybrid_lifetime import data,blocks
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);q.add_argument('--steps',type=int,default=800);a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ds=[blocks(v) for v in data()[0]];rows=[]
    for folder,seed in [('qtransformer-checkpoints',693201),('qtransformer-sparse-second',693202)]:
        row={'folder':folder,'arms':[]};rows.append(row);rng=np.random.default_rng(seed+100);indices=[];buf=np.empty(0,dtype=int);n=len(ds[0][0])-1
        for step in range(a.steps):
            if len(buf)<16:buf=np.concatenate((buf,rng.permutation(n)))
            indices.append(buf[:16].copy());buf=buf[16:]
        for kind in ('gelu','gelu-warm','gelu-warm-expanded'):
            path=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-{"gelu-warm" if "warm" in kind else "gelu"}.npz';w={k:v.astype(float) for k,v in np.load(path,allow_pickle=False).items()}
            original=AnalyticTransformer(w);v0,_=evaluate(original,ds[1]);t0,_=evaluate(original,ds[2])
            if kind.endswith('expanded'):
                extra=round((17267-sum(v.size for v in w.values()))/65);rr=np.random.default_rng(seed+172)
                w['block2.ffn.0.weight']=np.concatenate((w['block2.ffn.0.weight'],rr.uniform(-1/math.sqrt(32),1/math.sqrt(32),(extra,32))),axis=0);w['block2.ffn.0.bias']=np.concatenate((w['block2.ffn.0.bias'],np.zeros(extra)));w['block2.ffn.2.weight']=np.concatenate((w['block2.ffn.2.weight'],np.zeros((32,extra))),axis=1)
            model=AnalyticTransformer(w);err=float(np.max(abs(original.forward(ds[1][0][:16])-model.forward(ds[1][0][:16]))));assert err<1e-12
            opt=AdamW(model.w);total=0.;best=(v0['nll'],0,{k:v.copy() for k,v in model.w.items()});hist=[dict(update=0,train_seconds=0,validation=v0)];recent=[];x,y,m=ds[0]
            for step,idx in enumerate(indices,1):
                t=time.perf_counter();loss,g=model.loss_grad(x[idx],y[idx],m[idx]);lr=.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/a.steps))/2);opt.update(model.w,g,lr);total+=time.perf_counter()-t;recent.append(loss)
                if step%100==0 or step==a.steps:
                    val,_=evaluate(model,ds[1]);hist.append(dict(update=step,train_seconds=total,validation=val,mean_train_nll=float(np.mean(recent[-100:]))))
                    if val['nll']<best[0]:best=(val['nll'],step,{k:v.copy() for k,v in model.w.items()})
            model.w=best[2];val,_=evaluate(model,ds[1]);test,_=evaluate(model,ds[2]);out=a.out/f'{folder}-{kind}.npz';np.savez_compressed(out,**model.w)
            row['arms'].append(dict(arm=kind,params=sum(v.size for v in model.w.values()),before=t0,best_update=best[1],train_seconds=total,validation=val,test=test,history=hist,source_sha256=sha(path),weight_sha256=sha(out),weights_file=out.name))
            (a.out/'receipt.json').write_text(json.dumps({'scope':'continued archived actual matched/warm classical controls, different prior trained architecture; same subsequent schedule, expanded control parameter match','steps':a.steps,'rows':rows},indent=2,allow_nan=False)+'\n');print(folder,kind,best[1],round(val['perplexity'],5),round(test['perplexity'],5),total,flush=True)
if __name__=='__main__':main()
