"""Fresh Frankenstein corpus with matched qubit/qudit dimensions and count baseline."""
import argparse,gzip,hashlib,json,math,re,time
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer,AdamW
from axiom_gtc.coherent_amplitude_phase_r33 import AugmentedPhaseFeatures
from axiom_gtc.occupation_interference_features import OccupationInterferenceFeatures
from benchmark_r35_occupation_model import prepare,sha
from benchmark_r33_coherent_residual import base_engine,evaluate,ROOT
from benchmark_r4_hybrid_lifetime import blocks

PIN="2b97b7f8aad508649481d8dd4f6b54f9b965ddb3ba634e9151c815f537b49e42"
ARMS=("qubit-geometry","qutrit-geometry","wide-qubit","wide-qutrit","wide-ququart","r33-quantum","r33-classical","gelu")
WIDE={"wide-qubit":(32,2),"wide-qutrit":(7,3),"wide-ququart":(4,4)}

def corpus(path):
    assert sha(path)==PIN
    raw=path.read_text(encoding="utf-8-sig");s=raw[raw.index("You will rejoice to hear that no disaster"):raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")]
    s=re.sub("[^a-z]+"," ",s.lower()).strip()[:350000]
    assert len(s)==350000
    ids=np.array([" abcdefghijklmnopqrstuvwxyz".index(c) for c in s]);b=(0,245000,297500,350000)
    return [blocks(ids[i:j]) for i,j in zip(b,b[1:])],hashlib.sha256(s.encode()).hexdigest()

def table_rows(ds):
    x,y,mask=ds;keys=np.zeros(x.shape,np.int64);orders=np.broadcast_to(np.minimum(np.arange(x.shape[1])+1,3),x.shape)
    for k in range(3):
        q=np.zeros_like(x);q[:,k:]=x[:,:x.shape[1]-k];keys+=q*(27**k)
    return [(keys[(orders==j)&mask],y[(orders==j)&mask]) for j in (1,2,3)]

def count_fit(train,val,test):
    tr,va,te=map(table_rows,(train,val,test));tabs=[]
    for j,(k,y) in enumerate(tr,1):
        a=np.zeros((27**j,27),np.int64);np.add.at(a,(k,y),1);tabs.append(a)
    def score(rows,alpha):
        total=0.;correct=0;cnt=0
        for a,(k,y) in zip(tabs,rows):
            b=a[k];total+=float(-np.log((b[np.arange(len(y)),y]+alpha)/(b.sum(1)+27*alpha)).sum())
            correct+=np.count_nonzero(b.argmax(1)==y);cnt+=len(y)
        return dict(nll=total/cnt,perplexity=math.exp(total/cnt),accuracy=float(correct/cnt),targets=cnt)
    grid=[(v,score(va,v)) for v in (.01,.03,.1,.3,1.,3.,10.)];alpha,_=min(grid,key=lambda v:v[1]['nll'])
    return dict(alpha=alpha,validation=score(va,alpha),test=score(te,alpha))

def arm_model(w,arm,panel):
    if arm not in WIDE:return prepare(w,arm,panel)
    n,d=WIDE[arm];engine=AugmentedPhaseFeatures(base_engine(),OccupationInterferenceFeatures(n,d));w={k:v.copy() for k,v in w.items()}
    w['block2.ffn.output.weight']=np.concatenate((w['block2.ffn.output.weight'],np.zeros((32,23))),axis=1)
    return AnalyticTransformer(w,engine)

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);q.add_argument("--panel",type=int,required=True);q.add_argument("--corpus",type=Path,required=True);a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));panel=master['rows'][a.panel];folder=panel['folder']
    p=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz';w=dict(np.load(p,allow_pickle=False));ds,h=corpus(a.corpus)
    seed=35500+a.panel;rng=np.random.default_rng(seed);tx,ty,tm=ds[0];idx=[rng.choice(len(tx)-1,16,replace=False) for _ in range(400)]
    uniq=np.unique(np.concatenate(idx));restricted=tuple(x[uniq] for x in ds[0])
    counts=dict(full=count_fit(ds[0],ds[1],ds[2]),matched=count_fit(restricted,ds[1],ds[2]),unique_train_blocks=len(uniq))
    rows=[]
    for arm in ARMS:
        m=arm_model(w,arm,panel);opt=AdamW(m.w);v,_=evaluate(m,ds[1]);hist=[dict(step=0,validation=v)];best=(v['nll'],0,{k:v.copy() for k,v in m.w.items()});elapsed=0
        for step,ids in enumerate(idx,1):
            t=time.perf_counter();loss,g=m.loss_grad(tx[ids],ty[ids],tm[ids]);opt.update(m.w,g,.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/400))/2));elapsed+=time.perf_counter()-t
            if step%100==0:
                v,_=evaluate(m,ds[1]);hist.append(dict(step=step,validation=v))
                if v['nll']<best[0]:best=(v['nll'],step,{k:v.copy() for k,v in m.w.items()})
        m.w=best[2];val,_=evaluate(m,ds[1]);test,_=evaluate(m,ds[2])
        weights=a.out/f'{arm}.npz';np.savez_compressed(weights,**m.w)
        row=dict(arm=arm,params=sum(v.size for v in m.w.values()),updates=400,target_presentations=153600,best_step=best[1],train_seconds=elapsed,validation=val,test=test,history=hist,weight_sha256=sha(weights),weights_file=weights.name)
        rows.append(row)
        result=dict(folder=folder,source_sha256=sha(p),source_url="https://www.gutenberg.org/cache/epub/84/pg84.txt",raw_corpus_sha256=PIN,normalized_sha256=h,seed=seed,counts=counts,rows=rows)
        (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+"\n")
        print(folder,arm,test['perplexity'],elapsed,flush=True)
if __name__=="__main__":main()
