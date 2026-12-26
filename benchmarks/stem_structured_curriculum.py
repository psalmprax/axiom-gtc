"""Larger paired STEM curriculum, with fixed-width place-aligned tokenization.

Both encoders express the same problems; no answer digits or solver outputs enter
the prompt. The previous pilot is not modified and its test pairs stay excluded.
"""
import argparse,hashlib,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import stem_quantum_transformer as old
from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer

LENGTH=16
BATCH=64
EPOCHS=30
OPS="amfcepg"

def split_groups():
    data=old.data()
    val={r[3] for r in data["validation"]}
    prev={r[3] for r in data["test"]}
    prev_ood={r[3] for r in data["ood"]}
    rng=random.Random(261228)
    extra=[(a,b) for a in range(1,33) for b in range(a,33) if max(a,b)>24]
    rng.shuffle(extra)
    fresh=set(extra[:32]);extra_val=set(extra[32:48])
    training={(a,b) for a in range(1,33) for b in range(a,33)}-val-prev-prev_ood-fresh-extra_val
    ood=[(a,b) for a in range(33,49) for b in range(a,49)];rng.shuffle(ood)
    return {k:sorted(v) for k,v in {"train":training,"validation":val|extra_val,"old_test":prev,"old_ood_pairs":prev_ood,"fresh_test":fresh,"fresh_ood":set(ood[:64])}.items()}

def encode(a,b,format):
    rows=[]
    for index,(prompt,value,family) in enumerate(old.examples(a,b)):
        if format=="raw":
            answer=str(value)+"!"
        elif format=="aligned":
            # The missing-addend equation exposes a and the given sum, never b.
            right=a+b if index==6 else b
            da=f"{a:02d}"[::-1];db=f"{right:02d}"[::-1]
            prompt=OPS[index]+":"+da[0]+db[0]+da[1]+db[1]+"="
            answer=("+" if value>=0 else "-")+f"{abs(value):04d}"[::-1]+"!"
        else:raise ValueError("format")
        rows.append((prompt,answer,family,(min(a,b),max(a,b))))
    return rows

def dataset(format):
    return {name:[r for i,j in pairs for a,b in ([(i,j)] if i==j else [(i,j),(j,i)]) for r in encode(a,b,format)] for name,pairs in split_groups().items()}

def tensorize(rows):
    x=torch.full((len(rows),LENGTH),old.PAD,dtype=torch.long);y=torch.full_like(x,-100)
    for i,(prompt,answer,*_) in enumerate(rows):
        seq=[old.IDX[c] for c in prompt+answer]
        if len(seq)>LENGTH+1:raise ValueError("context")
        x[i,:len(seq)-1]=torch.tensor(seq[:-1]);y[i,len(prompt)-1:len(seq)-1]=torch.tensor(seq[len(prompt):])
    return x,y

@torch.no_grad()
def evaluate(model,rows,greedy=False):
    model.eval();x,y=tensorize(rows);nll=0.;n=0;ok=0;per={f:[0,0] for f in old.FAMILIES}
    for lo in range(0,len(rows),BATCH):
        logits=model(x[lo:lo+BATCH]);yy=y[lo:lo+BATCH]
        nll+=float(F.cross_entropy(logits.reshape(-1,len(old.VOCAB)),yy.flatten(),ignore_index=-100,reduction="sum"))
        n+=int((yy!=-100).sum())
        if greedy:
            r=rows[lo:lo+BATCH];cur=torch.full((len(r),LENGTH),old.PAD,dtype=torch.long)
            pos=torch.tensor([len(row[0])-1 for row in r]);done=[False]*len(r);outs=[""]*len(r)
            for i,row in enumerate(r):cur[i,:pos[i]+1]=torch.tensor([old.IDX[c] for c in row[0]])
            for step in range(6):
                indices=pos+step
                if int(indices.max())>=LENGTH:break
                nxt=model(cur)[torch.arange(len(r)),indices].argmax(-1)
                for i,k in enumerate(nxt.tolist()):
                    if not done[i]:
                        outs[i]+=old.VOCAB[k];done[i]=(k==old.EOS)
                        if indices[i]+1<LENGTH:cur[i,indices[i]+1]=k
                if all(done):break
            for row,pred in zip(r,outs):
                success=pred==row[1];ok+=success;per[row[2]][0]+=success;per[row[2]][1]+=1
    ans={"answer_token_nll":nll/n,"answer_tokens":n}
    if greedy:ans.update({"exact":ok,"examples":len(rows),"accuracy":ok/len(rows),"family_exact":per})
    return ans

def fit(mode,format,seed,outdir,budget=None,epochs=EPOCHS):
    torch.manual_seed(seed);model=sparse_quantum_transformer(mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.01)
    parts=dataset(format);x,y=tensorize(parts["train"]);rng=torch.Generator().manual_seed(seed+1)
    elapsed=0.;steps=0;curves=[];best=float("inf");beststate=None;best_epoch=0;digest=hashlib.sha256()
    per_epoch=math.ceil(len(x)/BATCH)
    for epoch in range(1,epochs+1 if budget is None else 1001):
        model.train()
        for ids in torch.randperm(len(x),generator=rng).split(BATCH):
            if budget is not None and elapsed>=budget:break
            if steps<per_epoch*epochs:digest.update(ids.numpy().tobytes())
            start=time.perf_counter();opt.zero_grad(set_to_none=True)
            z=model(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(old.VOCAB)),y[ids].flatten(),ignore_index=-100)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            elapsed+=time.perf_counter()-start;steps+=1
        val=evaluate(model,parts["validation"])
        curves.append({"epoch":epoch,"steps":steps,"training_seconds":elapsed,**val})
        if val["answer_token_nll"]<best:
            best=val["answer_token_nll"];beststate={k:v.detach().clone() for k,v in model.state_dict().items()};best_epoch=epoch
        if epoch==1 or epoch%5==0 or epoch==epochs:print(mode,format,seed,epoch,steps,round(elapsed,2),round(best,4),flush=True)
        if budget is not None and elapsed>=budget:break
    assert beststate is not None
    model.load_state_dict(beststate)
    name=f"stem-structured-{mode}-{format}-{seed}"+("-time" if budget is not None else "")+".npz"
    path=outdir/name
    np.savez_compressed(path,**{k:v.numpy() for k,v in beststate.items()})
    return {"parameters":sum(p.numel() for p in model.parameters()),"curves":curves,"epochs":len(curves),"steps":steps,"training_seconds":elapsed,"best_epoch":best_epoch,"batch_sha256":digest.hexdigest(),"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"metrics":{k:evaluate(model,parts[k],True) for k in parts if k!="train"}}

def run(out,outdir,seeds,epochs):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision("highest")
    outdir.mkdir(parents=True,exist_ok=True)
    groups=split_groups()
    results={"scope":"Research-only symbolic integer STEM conditions, fresh sparse quantum-hybrid and classical initialization. Place-aligned LSF decimal input and signed four-digit answer vs raw character representation. Old group holdouts excluded, new unseen pair and larger-range panels. Both architectures see same problem order; no solver at inference. Validation NLL selects checkpoint; exact-answer accuracy comparable but NLL across answer encodings is not.","epochs":epochs,"split_groups":groups,"sizes":{k:len(v) for k,v in dataset("aligned").items()},"dataset_sha256":{f:hashlib.sha256(json.dumps(dataset(f),sort_keys=True).encode()).hexdigest() for f in ("aligned","raw")},"seeds":{}}
    for seed in seeds:
        rr={};results["seeds"][str(seed)]=rr
        for mode,format in [("hybrid","aligned"),("classical","aligned"),("hybrid","raw"),("classical","raw")]:
            rr[mode+"_"+format]=fit(mode,format,seed,outdir,epochs=epochs)
            out.write_text(json.dumps(results,indent=2)+"\n")
        rr["classical_aligned_equal_time"]=fit("classical","aligned",seed,outdir,budget=rr["hybrid_aligned"]["training_seconds"],epochs=epochs)
        out.write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[261228]);p.add_argument("--epochs",type=int,default=EPOCHS);a=p.parse_args()
    run(a.out,a.checkpoint_dir,a.seeds,a.epochs)
