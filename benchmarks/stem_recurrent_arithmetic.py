"""Neural digit transition plus deterministic recurrent composition, no answer lookup."""
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import stem_quantum_transformer as old
from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer

L=8
B=64
MAX_EPOCHS=300
def prompt(op,a,b,c):return f"{op}:{a}{b}{c}="
def cell_truth(op,a,b,c):
    v=a+b+c if op=="a" else a-b-c
    return (v%10, int(v>=10) if op=="a" else int(v<0))
def local_data():
    rows=[]
    for op in ("a","m"):
        for a in range(10):
            for b in range(10):
                for c in range(2):
                    d,h=cell_truth(op,a,b,c);rows.append((prompt(op,a,b,c),f"{d}{h}!"))
    return rows
def tensors(rows):
    x=torch.zeros((len(rows),L),dtype=torch.long);y=torch.full_like(x,-100)
    for i,(p,r) in enumerate(rows):
        seq=torch.tensor([old.IDX[t] for t in p+r])
        x[i,:]=seq[:-1];y[i,5:]=seq[6:]
    return x,y

@torch.no_grad()
def predict(m,requests):
    """No cell_truth call, no stored table. Greedy next-token digit and state."""
    m.eval();ans=[]
    for lo in range(0,len(requests),B):
        r=requests[lo:lo+B];x=torch.zeros((len(r),L),dtype=torch.long)
        x[:,:6]=torch.tensor([[old.IDX[t] for t in prompt(*q)] for q in r])
        d=m(x)[:,5].argmax(-1);x[:,6]=d
        c=m(x)[:,6].argmax(-1);x[:,7]=c
        end=m(x)[:,7].argmax(-1)
        for i,j,k in zip(d.tolist(),c.tolist(),end.tolist()):
            v,h=old.VOCAB[i],old.VOCAB[j]
            ans.append((int(v),int(h)) if v.isascii() and v.isdigit() and h in "01" and k==old.EOS else None)
    return ans

@torch.no_grad()
def local_score(m):
    requests=[(op,a,b,c) for op in ("a","m") for a in range(10) for b in range(10) for c in range(2)]
    return sum(a==cell_truth(*r) for r,a in zip(requests,predict(m,requests)))

def recurrent(m,pairs,op):
    """Inputs parsed as decimal strings; model controls every digit and carry.
    Host only performs length alignment, comparison for subtraction sign,
    predicted-state routing, and output assembly, not integer arithmetic.
    """
    if op not in ("a","m") or not 1<=len(pairs)<=1024:raise ValueError("bounded addition/subtraction batch")
    for pair in pairs:
        if len(pair)!=2 or any(type(v) is not str or not 1<=len(v)<=1024 or not v.isascii() or not v.isdigit() or (len(v)>1 and v[0]=="0") for v in pair):raise ValueError("canonical unsigned decimal operands required")
    state=[];n=max(max(len(a),len(b)) for a,b in pairs)
    for a,b in pairs:
        neg=False
        if op=="m" and (len(a),a)<(len(b),b):a,b=b,a;neg=True
        state.append([a[::-1].ljust(n,"0"),b[::-1].ljust(n,"0"),0,[],neg,False])
    for i in range(n):
        live=[j for j,s in enumerate(state) if not s[5]]
        req=[(op,int(state[j][0][i]),int(state[j][1][i]),state[j][2]) for j in live]
        for j,out in zip(live,predict(m,req)):
            if out is None:state[j][5]=True;continue
            d,h=out;state[j][2]=h;state[j][3].append(str(d))
    result=[]
    for _,_,h,d,neg,bad in state:
        if bad or (op=="m" and h):result.append(None);continue
        if op=="a" and h:d.append(str(h))
        v="".join(reversed(d)).lstrip("0") or "0"
        result.append("-"+v if neg and v!="0" else v)
    return result

def panel(m):
    rng=random.Random(261229);p={}
    for width in (3,6,12,24,60):
        pairs=[(str(rng.randrange(10**(width-1),10**width)),str(rng.randrange(10**(width-1),10**width))) for _ in range(64)]
        # Long carry/borrow chains are included as explicit negative-stress examples.
        pairs += [("9"*width,"1"),("1"+"0"*(width-1),"1"),("1","9"*width),("0","0")]
        for op in ("a","m"):
            got=recurrent(m,pairs,op)
            truth=[str(int(a)+int(b) if op=="a" else int(a)-int(b)) for a,b in pairs]
            p[f"{op}{width}"]={"exact":sum(a==b for a,b in zip(got,truth)),"examples":len(pairs),"abstained":sum(a is None for a in got)}
    return p

def fit(mode,seed,outdir):
    torch.manual_seed(seed);m=sparse_quantum_transformer(mode);opt=torch.optim.AdamW(m.parameters(),lr=.004)
    x,y=tensors(local_data());rng=torch.Generator().manual_seed(seed+1)
    elapsed=0.;best=-1;beststate=None;history=[];steps=0
    for epoch in range(1,MAX_EPOCHS+1):
        m.train()
        for ids in torch.randperm(len(x),generator=rng).split(B):
            start=time.perf_counter();opt.zero_grad(set_to_none=True)
            z=m(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(old.VOCAB)),y[ids].flatten(),ignore_index=-100)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            elapsed+=time.perf_counter()-start;steps+=1
        if epoch%10==0 or epoch==MAX_EPOCHS:
            score=local_score(m);history.append({"epoch":epoch,"steps":steps,"local_exact":score,"seconds":elapsed})
            if score>best:
                best=score;beststate={k:v.detach().clone() for k,v in m.state_dict().items()}
            print(mode,seed,epoch,score,round(elapsed,2),flush=True)
            if score==400:break
    m.load_state_dict(beststate);path=outdir/f"stem-recurrent-{mode}-{seed}.npz"
    np.savez_compressed(path,**{k:v.numpy() for k,v in beststate.items()})
    return {"parameters":sum(p.numel() for p in m.parameters()),"history":history,"best_local_exact":best,"training_seconds":elapsed,"steps":steps,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"heldout_composed":panel(m)}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    results={"scope":"Finite complete 400-cell addition/borrow training set; unseen multi-digit problems only, not unseen digit transitions. Deterministic host applies learned transition output recurrently and never calculates result digits. Symbolic integer truth used only in data generation/verification. No general arithmetic, multiplication, or quantum advantage claim. Stop at all 400 local cells or 300 epochs.","seeds":{}}
    for seed in (261229,261230):
        results["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            results["seeds"][str(seed)][mode]=fit(mode,seed,a.checkpoint_dir);a.out.write_text(json.dumps(results,indent=2)+"\n")
