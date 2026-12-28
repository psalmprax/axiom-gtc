"""300-update controlled R35 feature pilot on frozen historical Alice split."""
import argparse, gzip, hashlib, json, math, time
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer, AdamW
from axiom_gtc.coherent_amplitude_phase_r33 import AugmentedPhaseFeatures
from axiom_gtc.occupation_interference_features import OccupationInterferenceFeatures
from benchmark_r33_coherent_residual import base_engine, evaluate, make_arm, ROOT
from benchmark_r33_adaptive_dictionary import make_engine
from benchmark_r4_hybrid_lifetime import data, blocks

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(w,arm,panel):
    if arm=="gelu":
        return make_arm(w,"learned-gelu",{},panel["seed"])
    if arm in ("r33-quantum","r33-classical"):
        kind=arm[4:];r=next(a for a in panel['arms'] if a['arm']==kind);engine=make_engine(kind,r['keys'],r['edges'])
    else:
        n,d=(14,2) if arm=="qubit-geometry" else (4,3)
        engine=AugmentedPhaseFeatures(base_engine(),OccupationInterferenceFeatures(n,d))
    w={k:v.copy() for k,v in w.items()}
    w['block2.ffn.output.weight']=np.concatenate((w['block2.ffn.output.weight'],np.zeros((32,23))),axis=1)
    return AnalyticTransformer(w,engine)

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);q.add_argument("--panel",type=int,required=True);a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'))
    panel=master['rows'][a.panel];folder=panel['folder'];p=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz'
    w=dict(np.load(p,allow_pickle=False));ds=[blocks(v) for v in data()[0]]
    seed=35350+a.panel;rng=np.random.default_rng(seed);tx,ty,tm=ds[0]
    idx=[rng.choice(len(tx)-1,16,replace=False) for _ in range(300)]
    ref=AnalyticTransformer(w,base_engine());base=ref.forward(ds[1][0][:1]);results=[]
    for arm in ("qubit-geometry","qutrit-geometry","r33-quantum","r33-classical","gelu"):
        m=prepare(w,arm,panel);assert np.max(abs(m.forward(ds[1][0][:1])-base))<1e-10
        opt=AdamW(m.w);val,_=evaluate(m,ds[1]);hist=[dict(step=0,validation=val)];best=(val['nll'],0,{k:v.copy() for k,v in m.w.items()});elapsed=0
        for step,ids in enumerate(idx,1):
            t=time.perf_counter();loss,g=m.loss_grad(tx[ids],ty[ids],tm[ids]);opt.update(m.w,g,.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/300))/2));elapsed+=time.perf_counter()-t
            if step%100==0:
                v,_=evaluate(m,ds[1]);hist.append(dict(step=step,validation=v))
                if v['nll']<best[0]:best=(v['nll'],step,{k:v.copy() for k,v in m.w.items()})
        m.w=best[2];val,_=evaluate(m,ds[1]);test,_=evaluate(m,ds[2])
        weights=a.out/f'{arm}.npz';np.savez_compressed(weights,**m.w)
        row=dict(arm=arm,params=sum(v.size for v in m.w.values()),updates=300,target_presentations=115200,best_step=best[1],train_seconds=elapsed,validation=val,test=test,history=hist,weight_sha256=sha(weights),weights_file=weights.name)
        results.append(row)
        (a.out/'receipt.json').write_text(json.dumps(dict(folder=folder,source_sha256=sha(p),seed=seed,scope="historical Alice regression, matched warm start and minibatches",rows=results),indent=2)+"\n")
        print(folder,arm,test,elapsed,flush=True)
if __name__=="__main__":main()
