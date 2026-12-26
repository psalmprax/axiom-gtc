"""Bounded trainable equation proposal and independently verified discovery."""
import argparse,hashlib,itertools,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import stem_quantum_transformer as old
from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer

PERMS=list(itertools.permutations(range(3)))
OPS="+-*"
POINTS=list(itertools.product(range(5),repeat=3))
L=24
B=32
EPOCHS=25

def binary(o,a,b):
    if o=="+":return a+b
    if o=="-":return a-b
    if o=="*":return a*b
    raise ValueError("operator")
def direct(code,xyz):
    a,b,c=(xyz[i] for i in PERMS[int(code[0])]);shape,o,p=code[1:]
    return binary(p,binary(o,a,b),c) if shape=="a" else binary(o,a,binary(p,b,c))
def polyop(o,a,b):
    z=[0]*8
    if o in "+-":return tuple(x+(y if o=="+" else -y) for x,y in zip(a,b))
    for i,x in enumerate(a):
        if not x:continue
        for j,y in enumerate(b):
            if not y:continue
            if i&j:raise ValueError("nonmultilinear")
            z[i|j]+=x*y
    return tuple(z)
def polynomial(code):
    a,b,c=(tuple(int(i==1<<j) for i in range(8)) for j in PERMS[int(code[0])]);shape,o,p=code[1:]
    return polyop(p,polyop(o,a,b),c) if shape=="a" else polyop(o,a,polyop(p,b,c))
def poly_value(poly,xyz):
    return sum(coef*math.prod(xyz[j] for j in range(3) if mask>>j&1) for mask,coef in enumerate(poly))
def grammar():
    out={}
    for i,s,o,p in itertools.product(range(6),"am",OPS,OPS):
        code=f"{i}{s}{o}{p}";q=polynomial(code);out.setdefault(q,code)
    return {code:poly for poly,code in out.items()}
GRAMMAR=grammar()
CODES=sorted(GRAMMAR)
HOLDOUT=set(CODES[i] for i in range(2,len(CODES),max(3,len(CODES)//5)))
# Holdout classes never supply a positive training instance.
def compatible(obs):
    return tuple(c for c in CODES if all(poly_value(GRAMMAR[c],xyz)==v for xyz,v in obs))
def verify(proposal,obs):
    ss=compatible(obs)
    return proposal if len(ss)==1 and proposal==ss[0] else None
def encode(obs):
    return "".join("".join(map(str,xyz))+("+" if v>=0 else "-")+f"{abs(v):02d}"[::-1] for xyz,v in obs)+"="
def panels():
    rng=random.Random(261236);seen=set();p=[]
    while len(p)<196:
        t=tuple(sorted(rng.sample(POINTS,3)))
        if t not in seen:seen.add(t);p.append(t)
    return {"train":p[:120],"validation":p[120:152],"test":p[152:]}
def dataset():
    out={}
    for name,ps in panels().items():
        rows={}
        codes=[c for c in CODES if c not in HOLDOUT] if name!="test" else CODES
        for j,pts in enumerate(ps):
            for c in codes:
                obs=tuple((xyz,direct(c,xyz)) for xyz in pts);ss=compatible(obs)
                category="ambiguous" if len(ss)>1 else ("unseen_equation" if ss[0] in HOLDOUT else "seen_equation")
                ans=ss[0] if len(ss)==1 else "?"
                rows[encode(obs)]=(encode(obs),ans+"!",category,obs)
            # Within representable range, incompatible rather than trivial >99 control.
            obs=[(xyz,direct(codes[j%len(codes)],xyz)) for xyz in pts]
            for delta in (-1,1,-2,2,-3,3):
                z=tuple(obs[:-1]+[(obs[-1][0],obs[-1][1]+delta)])
                if not compatible(z):
                    rows[encode(z)]=(encode(z),"?!","inconsistent",z);break
        out[name]=list(rows.values())
    return out

def tensorize(rows):
    x=torch.zeros((len(rows),L),dtype=torch.long);y=torch.full_like(x,-100)
    for i,(prompt,answer,*_) in enumerate(rows):
        seq=torch.tensor([old.IDX[t] for t in prompt+answer])
        x[i,:len(seq)-1]=seq[:-1];y[i,len(prompt)-1:len(seq)-1]=seq[len(prompt):]
    return x,y

@torch.no_grad()
def val_nll(m,rows):
    m.eval();x,y=tensorize(rows);loss=0.;n=0
    for i in range(0,len(x),B):
        z=m(x[i:i+B]);yy=y[i:i+B]
        loss+=float(F.cross_entropy(z.reshape(-1,len(old.VOCAB)),yy.flatten(),ignore_index=-100,reduction="sum"));n+=int((yy!=-100).sum())
    return loss/n

@torch.no_grad()
def proposals(m,rows):
    m.eval();out=[]
    for lo in range(0,len(rows),B):
        r=rows[lo:lo+B];x=torch.zeros((len(r),L),dtype=torch.long)
        x[:,:19]=torch.tensor([[old.IDX[t] for t in row[0]] for row in r])
        texts=[""]*len(r);done=[False]*len(r)
        for step in range(5):
            token=m(x)[:,18+step].argmax(-1)
            for i,k in enumerate(token.tolist()):
                if not done[i]:
                    texts[i]+=old.VOCAB[k];done[i]=(k==old.EOS)
                    x[i,19+step]=k
            if all(done):break
        out.extend(texts)
    return out

@torch.no_grad()
def ranks(m,rows):
    # Score the complete finite candidate vocabulary, not a cheap search.
    m.eval();result=[]
    for row in rows:
        prompt,answer,*_=row
        if answer=="?!":continue
        x,y=tensorize([(prompt,c+"!") for c in CODES])
        logits=m(x);lp=F.log_softmax(logits,dim=-1)
        yy=y.clamp(min=0);score=(lp.gather(2,yy[...,None]).squeeze(-1)*(y!=-100)).sum(1)
        order=torch.argsort(score,descending=True,stable=True).tolist()
        result.append((row[2],order.index(CODES.index(answer[:-1]))+1))
    return result

def evaluate(m,rows,full=False):
    pred=proposals(m,rows);cats={}
    for row,p in zip(rows,pred):
        prompt,answer,cat,obs=row
        v=verify(p[:-1] if p.endswith("!") else "",obs)
        d=cats.setdefault(cat,{"examples":0,"greedy_exact":0,"verified_accept":0,"unsafe_unverified":0,"oracle_unique":0})
        d["examples"]+=1;d["greedy_exact"]+=p==answer;d["verified_accept"]+=v is not None
        d["unsafe_unverified"]+=(p!="?!" and p!=answer);d["oracle_unique"]+=len(compatible(obs))==1
    if full:
        for cat,r in ranks(m,rows):
            d=cats[cat];d["rank_sum"]=d.get("rank_sum",0)+r;d["top3"]=d.get("top3",0)+(r<=3)
    return cats

def active_query():
    # Admit only grammar worlds; initial two measurements, exact minimax vs first separating.
    ps=panels()["test"];res={k:{"worlds":0,"resolved":0,"extra_queries":0,"worst_queries":0} for k in ("minimax","first")}
    for pts in ps:
        for hidden in CODES:
            initial=[(x,direct(hidden,x)) for x in pts[:2]]
            for mode in res:
                obs=initial.copy();ss=compatible(obs);q=0
                while len(ss)>1 and q<5:
                    used={x for x,v in obs};best=None
                    for x in POINTS:
                        if x in used:continue
                        counts={}
                        for c in ss:
                            v=poly_value(GRAMMAR[c],x);counts[v]=counts.get(v,0)+1
                        if len(counts)<2:continue
                        score=max(counts.values())
                        if best is None or score<best[0]:best=(score,x)
                        if mode=="first":break
                    if best is None:break
                    x=best[1];obs.append((x,direct(hidden,x)));q+=1;ss=compatible(obs)
                v=res[mode];v["worlds"]+=1;v["resolved"]+=ss==(hidden,);v["extra_queries"]+=q;v["worst_queries"]=max(v["worst_queries"],q)
    return res

def fit(mode,seed,parts,outdir):
    torch.manual_seed(seed);m=sparse_quantum_transformer(mode);opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    x,y=tensorize(parts["train"]);rng=torch.Generator().manual_seed(seed+1)
    elapsed=0.;steps=0;best=float("inf");state=None;history=[]
    for epoch in range(1,EPOCHS+1):
        m.train()
        for ids in torch.randperm(len(x),generator=rng).split(B):
            start=time.perf_counter();opt.zero_grad(set_to_none=True)
            z=m(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(old.VOCAB)),y[ids].flatten(),ignore_index=-100)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            elapsed+=time.perf_counter()-start;steps+=1
        val=val_nll(m,parts["validation"]);history.append({"epoch":epoch,"steps":steps,"validation_nll":val,"seconds":elapsed})
        if val<best:best=val;state={k:v.detach().clone() for k,v in m.state_dict().items()};best_epoch=epoch
        if epoch==1 or epoch%5==0:print(mode,seed,epoch,round(elapsed,2),round(best,5),flush=True)
    m.load_state_dict(state);path=outdir/f"stem-equation-{mode}-{seed}.npz";np.savez_compressed(path,**{k:v.numpy() for k,v in state.items()})
    return {"parameters":sum(p.numel() for p in m.parameters()),"history":history,"best_epoch":best_epoch,"training_seconds":elapsed,"steps":steps,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"test":evaluate(m,parts["test"],True)}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    parts=dataset()
    result={"scope":"Finite multilinear equation grammar, three observed integer tuples. Model proposes program code or abstention. Independent polynomial verifier certifies only a unique grammar-consistent proposal; exhaustive exact search baseline and active query comparison. No general scientific discovery or quantum advantage claim.","raw_syntax_count":108,"grammar":GRAMMAR,"heldout_equations":sorted(HOLDOUT),"data_sha256":hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest(),"sizes":{k:len(v) for k,v in parts.items()},"active_query":active_query(),"seeds":{}}
    print("GRAMMAR",len(CODES),sorted(HOLDOUT),result["sizes"],result["active_query"],flush=True)
    for seed in (261236,261237):
        result["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            result["seeds"][str(seed)][mode]=fit(mode,seed,parts,a.checkpoint_dir);a.out.write_text(json.dumps(result,indent=2)+"\n")
