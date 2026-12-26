"""Research-only STEM symbolic-sequence training with disjoint operand groups."""
import argparse, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer

VOCAB = "_!0123456789+-*%=^:mfpceag?"
assert len(VOCAB)==27 and len(set(VOCAB))==27
IDX = {c:i for i,c in enumerate(VOCAB)}
PAD, EOS = IDX["_"], IDX["!"]
BATCH, LENGTH, EPOCHS = 32, 24, 10
SEED = 261226
FAMILIES = ("math_add","math_sub","physics_force","coding_mod","coding_xor","engineering_perimeter","algebra_missing")

def examples(a,b):
    # Dimensionless integer exercises; symbolic equations, not natural-language STEM.
    return [
        (f"m:{a}+{b}=",a+b,FAMILIES[0]),
        (f"m:{a}-{b}=",a-b,FAMILIES[1]),
        (f"f:{a}*{b}=",a*b,FAMILIES[2]),
        (f"c:{a}%{b}=",a%b,FAMILIES[3]),
        (f"c:{a}^{b}=",a^b,FAMILIES[4]),
        (f"p:{a}+{b}=",2*(a+b),FAMILIES[5]),
        (f"a:{a}+g={a+b}:g=",b,FAMILIES[6])
    ]

def data():
    rng=random.Random(SEED)
    groups=[(a,b) for a in range(1,17) for b in range(a,17)]
    rng.shuffle(groups)
    chunks=[groups[:95],groups[95:115],groups[115:]]
    def expand(gs):
        return [(p,str(v)+"!",family,(min(a,b),max(a,b))) for i,j in gs for a,b in ([(i,j)] if i==j else [(i,j),(j,i)]) for p,v,family in examples(a,b)]
    parts={name:expand(gs) for name,gs in zip(("train","validation","test"),chunks)}
    parts["ood"]=expand([(a,b) for a in range(17,25) for b in range(a,25)])
    return parts

def tensorize(rows):
    x=torch.full((len(rows),LENGTH),PAD,dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,(prompt,answer,*_) in enumerate(rows):
        seq=[IDX[c] for c in prompt+answer]
        assert len(seq)<=LENGTH+1
        x[i,:len(seq)-1]=torch.tensor(seq[:-1])
        y[i,len(prompt)-1:len(seq)-1]=torch.tensor(seq[len(prompt):])
    return x,y

@torch.no_grad()
def evaluate(model,rows,greedy=False):
    model.eval();x,y=tensorize(rows);nll=0.;n=0;ok=0;per={f:[0,0] for f in FAMILIES}
    for lo in range(0,len(rows),BATCH):
        logits=model(x[lo:lo+BATCH]);yy=y[lo:lo+BATCH]
        nll+=float(F.cross_entropy(logits.reshape(-1,len(VOCAB)),yy.flatten(),ignore_index=-100,reduction="sum"))
        n+=int((yy!=-100).sum())
        if greedy:
            r=rows[lo:lo+BATCH];cur=torch.full((len(r),LENGTH),PAD,dtype=torch.long)
            pos=torch.tensor([len(row[0])-1 for row in r]);done=[False]*len(r);outs=[""]*len(r)
            for i,row in enumerate(r):cur[i,:pos[i]+1]=torch.tensor([IDX[c] for c in row[0]])
            for step in range(5):
                nxt=model(cur)[torch.arange(len(r)),pos+step].argmax(-1)
                for i,k in enumerate(nxt.tolist()):
                    if not done[i]:
                        outs[i]+=VOCAB[k];done[i]=(k==EOS)
                        cur[i,pos[i]+step+1]=k
                if all(done):break
            for row,pred in zip(r,outs):
                success=pred==row[1];ok+=success;per[row[2]][0]+=success;per[row[2]][1]+=1
    ans={"answer_token_nll":nll/n,"perplexity":math.exp(nll/n),"answer_tokens":n}
    if greedy:ans.update({"exact":ok,"examples":len(rows),"accuracy":ok/len(rows),"family_exact":per})
    return ans

def fit(mode,parts,seed,outdir,budget=None):
    torch.manual_seed(seed);model=sparse_quantum_transformer(mode)
    opt=torch.optim.AdamW(model.parameters(),lr=0.003,weight_decay=.01)
    x,y=tensorize(parts["train"]);rng=torch.Generator().manual_seed(seed+1)
    elapsed=0.;steps=0;curves=[];best=float("inf");beststate=None;best_epoch=0;stale=0;digest=hashlib.sha256()
    def train_epoch():
        nonlocal elapsed,steps
        model.train()
        for ids in torch.randperm(len(x),generator=rng).split(BATCH):
            if budget is not None and elapsed>=budget:break
            if steps<math.ceil(len(x)/BATCH)*EPOCHS:digest.update(ids.numpy().tobytes())
            start=time.perf_counter();opt.zero_grad(set_to_none=True)
            z=model(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(VOCAB)),y[ids].flatten(),ignore_index=-100)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            elapsed+=time.perf_counter()-start;steps+=1
    for epoch in range(1,EPOCHS+1 if budget is None else 1001):
        train_epoch()
        val=evaluate(model,parts["validation"])
        curves.append({"epoch":epoch,"steps":steps,"training_seconds":elapsed,**val})
        if val["answer_token_nll"]<best:
            best=val["answer_token_nll"];beststate={k:v.detach().clone() for k,v in model.state_dict().items()};best_epoch=epoch;stale=0
        else:stale+=1
        print(mode,seed,epoch,steps,round(elapsed,2),round(val["answer_token_nll"],4),flush=True)
        if budget is not None and elapsed>=budget:break
        if budget is None and stale>=3:break
    assert beststate is not None
    model.load_state_dict(beststate)
    name=f"stem-{mode}-{seed}"+("-time" if budget is not None else "")+".npz"
    path=outdir/name
    np.savez_compressed(path,**{k:v.numpy() for k,v in beststate.items()})
    return {"parameters":sum(p.numel() for p in model.parameters()),"curves":curves,"epochs":len(curves),"steps":steps,"training_seconds":elapsed,"best_epoch":best_epoch,"batch_sha256":digest.hexdigest(),"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"metrics":{k:evaluate(model,parts[k],True) for k in ("validation","test","ood")}}

def run(output,outdir,seeds):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision("highest")
    parts=data();outdir.mkdir(parents=True,exist_ok=True)
    results={"scope":"Synthetic symbolic STEM exercises only, fresh training of the existing sparse quantum-hybrid and parameter-matched classical transformer. Exact CPU simulation, no QPU or broad STEM reasoning claim. Pair groups held out across all families; validation selects checkpoints; OOD uses larger operands. Equal-time classical trained separately; actual optimizer time, excluding evaluation.","vocab":VOCAB,"sizes":{k:len(v) for k,v in parts.items()},"data_sha256":hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest(),"seeds":{}}
    for seed in seeds:
        hy=fit("hybrid",parts,seed,outdir)
        cl=fit("classical",parts,seed,outdir)
        eq=fit("classical",parts,seed,outdir,hy["training_seconds"])
        results["seeds"][str(seed)]={"hybrid":hy,"classical":cl,"classical_equal_time":eq,"matched_batch_order":hy["batch_sha256"]==cl["batch_sha256"]}
        output.write_text(json.dumps(results,indent=2)+"\n")
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[261226,261227]);a=p.parse_args()
    run(a.out,a.checkpoint_dir,a.seeds)
