"""Full-model validation of the 83-operation candidate, same actual weights."""
from pathlib import Path
import argparse,json,time,random,statistics
import numpy as np
from axiom_gtc.causal_fusion_r32 import R32ContinuumCausalModel
from benchmark_r4_hybrid_lifetime import data,blocks
ROOT=Path(__file__).resolve().parents[1]
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);q.add_argument('--prior',type=Path,required=True);a=q.parse_args()
    prior=json.loads(a.prior.read_text())['rows'];chosen={r['folder']:r['validation_selected'] for r in prior if r['mode']=='wide-phase'};lib=ROOT/'native/continuum_phase/bin/linux-x86_64';source=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide';vt,_,_=blocks(data()[0][1]);tx,ty,tm=blocks(data()[0][2]);rng=np.random.default_rng(42);order=random.Random(92173);rows=[]
    for folder in ('qtransformer-checkpoints','qtransformer-sparse-second'):
        path=source/f'{folder}-wide-phase.npz'
        models={k:R32ContinuumCausalModel(path,'wide-phase',lib/'libphase_factored_r32.so',route=k+'_avx512',fusion='vector',fusion_library=lib/'libcausal_fusion_r32.so') for k in ('factor','baseline','search')}
        _,aa=models['factor'].forward_with_angles(vt[:16]);u=rng.normal(size=(len(aa),23));r,g=models['factor'].plan.evaluate(aa,u);v,h=models['search'].plan.evaluate(aa,u);e=max(float(np.max(abs(r-v))),float(np.max(abs(g-h))));assert e<1e-10
        def run(tokens):
            times={k:[] for k in models};out={}
            for _ in range(7):
                keys=list(models);order.shuffle(keys)
                for k in keys:
                    t=time.perf_counter();out[k]=np.concatenate([models[k](tokens[i:i+32]) for i in range(0,len(tokens),32)]);times[k].append(time.perf_counter()-t)
            return times,out
        val,vo=run(vt);test,to=run(tx);vm={k:statistics.median(v) for k,v in val.items()};mm={k:statistics.median(v) for k,v in test.items()};old=chosen[folder].split('-')[0]
        for k in models:assert np.max(abs(to[k]-to[old]))<1e-9 and np.array_equal(to[k].argmax(-1)[tm],to[old].argmax(-1)[tm])
        admitted=vm[old]>=1.03*vm['search'];rows.append(dict(folder=folder,old_selected=old,selected='search' if admitted else old,admitted=admitted,kernel_max_error=e,validation_medians=vm,test_medians=mm,test_speedup=mm[old]/mm['search'],validation_times=val,test_times=test))
        a.out.write_text(json.dumps({'scope':'same trained weights; validation admission of 83-operation candidate vs prior selected fused-vector route; no score change','rows':rows},indent=2)+'\n');print(folder,rows[-1]['selected'],rows[-1]['test_speedup'],e,flush=True)
if __name__=='__main__':main()
