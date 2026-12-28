"""Fresh arithmetic answer-only transfer; no train/test tuple overlap."""
import argparse,gzip,hashlib,json,math,time
from pathlib import Path
import numpy as np
from axiom_gtc.analytic_transformer_r33 import AdamW
from benchmark_r35_occupation_model import prepare,sha
from benchmark_r33_coherent_residual import evaluate,ROOT

ALPHABET=" abcdefghijklmnopqrstuvwxyz"
LETTERS=ALPHABET[1:]

def split():
    train=[];val=[];test=[];ood=[]
    for m in list(range(5,26,2))+[6,10,14,18,22,24,26]:
        for x in range(m):
            for y in range(m):
                row=(m,x,y)
                if m%2==0:ood.append(row);continue
                h=int(hashlib.sha256(f"R35:{m}:{x}:{y}".encode()).hexdigest()[:8],16)%100
                (train if h<70 else val if h<85 else test).append(row)
    for i,a in enumerate((train,val,test,ood)):
        for b in (train,val,test,ood)[i+1:]:assert not set(a)&set(b)
    return train,val,test,ood

def arrays(rows):
    a=np.zeros((len(rows),24),np.int64);b=a.copy();mask=np.zeros(a.shape,bool)
    for i,(m,x,y) in enumerate(rows):
        prefix=f"{LETTERS[x]} plus {LETTERS[y]} mod {LETTERS[m-1]} is "
        answer=LETTERS[(x+y)%m];s=prefix+answer
        a[i,:len(s)-1]=[ALPHABET.index(c) for c in s[:-1]]
        b[i,:len(s)-1]=[ALPHABET.index(c) for c in s[1:]]
        mask[i,len(s)-2]=True
        # Decode the represented expression independently from the prompt.
        tok=prefix.split(); pred=(LETTERS.index(tok[0])+LETTERS.index(tok[2]))%(LETTERS.index(tok[4])+1)
        assert LETTERS[pred]==answer
    return a,b,mask

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);q.add_argument("--panel",type=int,required=True);a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    master=json.load(gzip.open(ROOT/'benchmarks/coherent_residual_r33/adaptive.json.gz'));panel=master['rows'][a.panel];folder=panel['folder']
    p=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz';w=dict(np.load(p,allow_pickle=False))
    raw=split();ds=[arrays(q) for q in raw];seed=35400+a.panel;rng=np.random.default_rng(seed);tx,ty,tm=ds[0]
    idx=[rng.choice(len(tx),16,replace=False) for _ in range(600)]
    rows=[]
    for arm in ("qubit-geometry","qutrit-geometry","r33-quantum","r33-classical","gelu"):
        m=prepare(w,arm,panel);opt=AdamW(m.w);v,_=evaluate(m,ds[1]);hist=[dict(step=0,validation=v)];best=(v['nll'],0,{k:v.copy() for k,v in m.w.items()});elapsed=0
        for step,ids in enumerate(idx,1):
            t=time.perf_counter();loss,g=m.loss_grad(tx[ids],ty[ids],tm[ids]);opt.update(m.w,g,.0015*(.25+.75*(1+math.cos(math.pi*(step-1)/600))/2));elapsed+=time.perf_counter()-t
            if step%100==0:
                v,_=evaluate(m,ds[1]);hist.append(dict(step=step,validation=v))
                if v['nll']<best[0]:best=(v['nll'],step,{k:v.copy() for k,v in m.w.items()})
        m.w=best[2];val,_=evaluate(m,ds[1]);test,_=evaluate(m,ds[2]);ood,_=evaluate(m,ds[3])
        weights=a.out/f'{arm}.npz';np.savez_compressed(weights,**m.w)
        row=dict(arm=arm,params=sum(v.size for v in m.w.values()),updates=600,target_presentations=9600,best_step=best[1],train_seconds=elapsed,validation=val,test=test,unseen_modulus=ood,history=hist,weight_sha256=sha(weights),weights_file=weights.name)
        rows.append(row)
        result=dict(folder=folder,source_sha256=sha(p),seed=seed,split_counts=list(map(len,raw)),
                    split_sha256=hashlib.sha256(json.dumps(raw).encode()).hexdigest(),symbolic_solver_accuracy=1.0,rows=rows)
        (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+"\n")
        print(folder,arm,test['accuracy'],ood['accuracy'],elapsed,flush=True)
if __name__=="__main__":main()
