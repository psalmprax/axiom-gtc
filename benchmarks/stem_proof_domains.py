"""Finite algebra/topology/logic and constructive analysis certificate training."""
import argparse,hashlib,itertools,json,random,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from axiom_gtc.hybrid_quantum_transformer import Block
from axiom_gtc.sparse_causal_quantum_ffn import SparseCausalQuantumFFN

L=64;B=16;EPOCHS=20
digits=[f"v{i}" for i in range(-20,64)]
def v(i):return f"v{i}"
def num(t):return int(t[1:]) if t.startswith("v") else (_ for _ in ()).throw(ValueError())
EOS="EOS"

def group_label(t):
    n=len(t)
    for a,b,c in itertools.product(range(n),repeat=3):
        if t[t[a][b]][c]!=t[a][t[b][c]]:return ["assoc_fail",v(a),v(b),v(c),EOS]
    ids=[e for e in range(n) if all(t[e][a]==t[a][e]==a for a in range(n))]
    if not ids:return ["no_id",EOS]
    e=ids[0]
    for a in range(n):
        if not any(t[a][b]==t[b][a]==e for b in range(n)):return ["inverse_fail",v(e),v(a),EOS]
    return ["group_yes",v(e),EOS]

def group_verify(t,p):
    n=len(t)
    try:
        if p[-1]!=EOS:return False
        if p[0]=="assoc_fail" and len(p)==5:
            a,b,c=map(num,p[1:4]);return all(0<=i<n for i in (a,b,c)) and t[t[a][b]][c]!=t[a][t[b][c]]
        ids=[e for e in range(n) if all(t[e][a]==t[a][e]==a for a in range(n))]
        if p==["no_id",EOS]:return not ids
        if p[0]=="inverse_fail" and len(p)==4:
            e,a=map(num,p[1:3]);return e in ids and 0<=a<n and not any(t[a][b]==t[b][a]==e for b in range(n))
        if p[0]=="group_yes" and len(p)==3:
            e=num(p[1]);return e in ids and all(any(t[a][b]==t[b][a]==e for b in range(n)) for a in range(n)) and all(t[t[a][b]][c]==t[a][t[b][c]] for a,b,c in itertools.product(range(n),repeat=3))
    except (ValueError,IndexError):return False
    return False

def cyclic(n):return tuple(tuple((a+b)%n for b in range(n)) for a in range(n))
def s3():
    ps=list(itertools.permutations(range(3)))
    return tuple(tuple(ps.index(tuple(a[b[i]] for i in range(3))) for b in ps) for a in ps)
def relabel(t,p):
    n=len(t);inv={q:i for i,q in enumerate(p)}
    return tuple(tuple(p[t[inv[a]][inv[b]]] for b in range(n)) for a in range(n))
def groups(rng):
    bases=[];seen=set()
    for _ in range(5000):
        t=rng.choice([cyclic(5),cyclic(6),s3()])
        p=rng.sample(range(len(t)),len(t));g=relabel(t,p)
        if g not in seen:seen.add(g);bases.append(g)
        if len(bases)==180:break
    assert len(bases)==180
    rng.shuffle(bases);out={k:[] for k in ("train","validation","test")};all_tables=set()
    # Reserve positives globally; keep mutations within base split.
    reserved=set(bases)
    for i,t in enumerate(bases):
        split="train" if i<130 else "validation" if i<155 else "test"
        for k in range(3):
            if k==0:g=t
            else:
                for _ in range(100):
                    a,b=rng.randrange(len(t)),rng.randrange(len(t));q=[list(row) for row in t];q[a][b]=(q[a][b]+rng.randrange(1,len(t)))%len(t);g=tuple(map(tuple,q))
                    if g not in all_tables and g not in reserved and group_label(g)[0]!="group_yes":break
                else:continue
            all_tables.add(g);out[split].append((["algebra",v(len(g))]+[v(x) for row in g for x in row]+["solve"],group_label(g),"algebra",g))
    return out

def topo_label(f,n=4):
    full=(1<<n)-1;ss=set(f)
    if 0 not in ss:return ["missing_empty",EOS]
    if full not in ss:return ["missing_full",EOS]
    for a,b in itertools.product(sorted(ss),repeat=2):
        if a|b not in ss:return ["union_fail",v(a),v(b),EOS]
        if a&b not in ss:return ["intersect_fail",v(a),v(b),EOS]
    return ["topology_yes",EOS]
def topo_verify(f,p,n=4):
    ss=set(f);full=(1<<n)-1
    try:
        if p==["missing_empty",EOS]:return 0 not in ss
        if p==["missing_full",EOS]:return full not in ss
        if p==["topology_yes",EOS]:return 0 in ss and full in ss and all(a|b in ss and a&b in ss for a,b in itertools.product(ss,repeat=2))
        if len(p)==4 and p[-1]==EOS:
            a,b=map(num,p[1:3])
            if a not in ss or b not in ss:return False
            return (p[0]=="union_fail" and a|b not in ss) or (p[0]=="intersect_fail" and a&b not in ss)
    except (ValueError,IndexError):return False
    return False
def topology(rng):
    pos=[]
    for mask in range(1<<14):
        f=(0,)+tuple(i+1 for i in range(14) if mask>>i&1)+(15,)
        if topo_label(f)[0]=="topology_yes":pos.append(f)
    rng.shuffle(pos);pos=pos[:180];neg=[];seen=set(pos)
    # Balance invalid families with negatives missing required sets and closure failures.
    while len(neg)<180:
        mask=rng.randrange(1<<16);f=tuple(i for i in range(16) if mask>>i&1)
        if f in seen or topo_label(f)[0]=="topology_yes":continue
        seen.add(f);neg.append(f)
    out={k:[] for k in ("train","validation","test")}
    for arr in (pos,neg):
        for i,f in enumerate(arr):
            k="train" if i<120 else "validation" if i<150 else "test"
            out[k].append((["topology"]+[v(int(i in f)) for i in range(16)]+["solve"],topo_label(f),"topology",f))
    return out

def truth_eval(tokens,bits):
    stack=[]
    for q in tokens:
        if q in ("x","y","z"):stack.append(bool(bits>>(ord(q)-ord("x"))&1))
        elif q=="not":stack.append(not stack.pop())
        elif q in ("and","or","implies"):
            b,a=stack.pop(),stack.pop()
            stack.append(a and b if q=="and" else a or b if q=="or" else (not a or b))
        else:raise ValueError("invalid logic token")
    if len(stack)!=1:raise ValueError("invalid logic stack")
    return stack[0]
def logic_label(t):
    a=[truth_eval(t,i) for i in range(8)]
    if all(a):return ["tautology",EOS]
    if not any(a):return ["contradiction",EOS]
    return ["contingent",v(a.index(True)),v(a.index(False)),EOS]
def logic_verify(t,p):
    try:
        if p==["tautology",EOS]:return all(truth_eval(t,i) for i in range(8))
        if p==["contradiction",EOS]:return not any(truth_eval(t,i) for i in range(8))
        if len(p)==4 and p[0]=="contingent" and p[-1]==EOS:
            a,b=map(num,p[1:3]);return 0<=a<8 and 0<=b<8 and truth_eval(t,a) and not truth_eval(t,b)
    except (IndexError,ValueError):return False
    return False
def logic(rng):
    def tree(depth):
        if depth==0 or rng.random()<.25:return (rng.choice(("x","y","z")),)
        a=tree(depth-1);o=rng.choice(("not","and","or","implies"))
        return a+(o,) if o=="not" else a+tree(depth-1)+(o,)
    out={k:[] for k in ("train","validation","test")};seen=set()
    for k,target,depth in (("train",450,3),("validation",90,3),("test",150,4)):
        rows=[]
        while len(rows)<target:
            t=tree(depth);mode=rng.randrange(3)
            if mode==1:t=t+t+("not","or")
            elif mode==2:t=t+t+("not","and")
            if len(t)>54 or t in seen:continue
            seen.add(t);rows.append((["logic"]+list(t)+["solve"],logic_label(t),"logic",t))
        out[k]=rows
    return out

PLAN=["c","q","mul","p","floor_div","one","add",EOS]
RULE={"reciprocal":"monotone_reciprocal","square":"square_bound","geometric":"geometric_bound"}
def analysis_label(f):return [RULE[f]]+PLAN
def analysis_plan(p,c,q,d,eps):
    # Independent verifier computes a proposed bound from the emitted program.
    stack=[];vals={"c":c,"q":q,"p":eps,"d":d,"one":1}
    try:
        for t in p:
            if t in vals:stack.append(vals[t]);continue
            if len(stack)<2 or t not in ("mul","floor_div","add","sub"):return None
            b,a=stack.pop(),stack.pop()
            stack.append(a*b if t=="mul" else a//b if t=="floor_div" else a+b if t=="add" else a-b)
        return stack[0] if len(stack)==1 else None
    except (ZeroDivisionError,OverflowError):return None
def analysis_verify(obj,p):
    f,c,d,eps,q=obj
    if f not in RULE or c<0 or d<0 or eps<=0 or q<=0:return False
    if len(p)<3 or p[0]!=RULE[f] or p[-1]!=EOS:return False
    n=analysis_plan(p[1:-1],c,q,d,eps)
    if n is None or not 1<=n<=4096:return False
    # Exact rational inequality plus monotonicity on integers n>=N;
    # all coefficients are positive and shift d>=0 by construction.
    if f=="reciprocal":return eps*(n+d)>c*q
    if f=="square":return eps*(n+d)**2>c*q
    return eps*(1<<n)>c*q
def analysis_data(rng):
    out={k:[] for k in ("train","validation","test")};seen=set()
    for split,n,high in (("train",240,9),("validation",60,9),("test",90,25)):
        while len(out[split])<n:
            f=rng.choice(list(RULE));obj=(f,rng.randint(1,high),rng.randint(0,5),rng.randint(1,high),rng.randint(1,high))
            if obj in seen or (split=="test" and max(obj[1],obj[3],obj[4])<=9):continue
            seen.add(obj);_,c,d,p,q=obj
            out[split].append((["analysis",f,v(c),v(d),v(p),v(q),"solve"],analysis_label(f),"analysis",obj))
    return out
def norm_verify(obj,p):
    try:return len(p)==3 and p[0]=="norm_bound" and p[-1]==EOS and num(p[1])>=max(map(abs,obj))
    except (IndexError,ValueError):return False
def norms(rng):
    out={k:[] for k in ("train","validation","test")};seen=set()
    for split,n,hi in (("train",180,9),("validation",40,9),("test",60,15)):
        while len(out[split])<n:
            a=tuple(rng.randint(-hi,hi) for _ in range(4))
            if a in seen or (split=="test" and max(map(abs,a))<=9):continue
            seen.add(a);out[split].append((["functional"]+[v(x) for x in a]+["solve"],["norm_bound",v(max(map(abs,a))),EOS],"functional",a))
    return out
def verify(row,p):
    obj=row[3];domain=row[2]
    return {"algebra":group_verify,"topology":topo_verify,"logic":logic_verify,"analysis":analysis_verify,"functional":norm_verify}[domain](obj,p)
def dataset():
    rng=random.Random(261253);out={k:[] for k in ("train","validation","test")}
    for fn in (groups,topology,logic,analysis_data,norms):
        for k,rows in fn(rng).items():out[k].extend(rows)
    return out

VOCAB=sorted(set(digits)|{"PAD",EOS,"solve","algebra","topology","logic","analysis","functional","assoc_fail","no_id","inverse_fail","group_yes","missing_empty","missing_full","union_fail","intersect_fail","topology_yes","x","y","z","not","and","or","implies","tautology","contradiction","contingent","reciprocal","square","geometric","norm_bound"}|set(RULE.values())|set(PLAN))
IDX={t:i for i,t in enumerate(VOCAB)};PAD=IDX["PAD"]
class Model(nn.Module):
    def __init__(self,mode):
        super().__init__();d=48
        self.token=nn.Embedding(len(VOCAB),d);self.pos=nn.Embedding(L,d)
        self.block1=Block(d,4,nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Linear(96,d)))
        self.block2=Block(d,4,nn.Identity());self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,len(VOCAB))
        self.block2.ffn=SparseCausalQuantumFFN(d,4) if mode=="hybrid" else nn.Sequential(nn.Linear(d,10),nn.GELU(),nn.Linear(10,d))
    def forward(self,t):
        x=self.token(t)+self.pos(torch.arange(t.shape[1],device=t.device))[None,:,:]
        return self.head(self.norm(self.block2(self.block1(x))))
def tensors(rows):
    x=torch.full((len(rows),L),PAD,dtype=torch.long);y=torch.full_like(x,-100)
    for i,(prompt,answer,*_) in enumerate(rows):
        seq=torch.tensor([IDX[t] for t in prompt+answer]);assert len(seq)<=L+1
        x[i,:len(seq)-1]=seq[:-1];y[i,len(prompt)-1:len(seq)-1]=seq[len(prompt):]
    return x,y
@torch.no_grad()
def val(m,rows):
    m.eval();x,y=tensors(rows);total=0.;n=0
    for i in range(0,len(x),B):
        yy=y[i:i+B];z=m(x[i:i+B]);total+=float(F.cross_entropy(z.reshape(-1,len(VOCAB)),yy.flatten(),ignore_index=-100,reduction="sum"));n+=int((yy!=-100).sum())
    return total/n
@torch.no_grad()
def predict(m,rows):
    m.eval();out=[]
    for lo in range(0,len(rows),B):
        r=rows[lo:lo+B];x=torch.full((len(r),L),PAD,dtype=torch.long);pos=torch.tensor([len(row[0])-1 for row in r]);done=[False]*len(r);texts=[[] for _ in r]
        for i,row in enumerate(r):x[i,:len(row[0])]=torch.tensor([IDX[t] for t in row[0]])
        for step in range(12):
            ix=pos+step;safe=ix.clamp(max=L-1);nxt=m(x)[torch.arange(len(r)),safe].argmax(-1)
            for i,k in enumerate(nxt.tolist()):
                if not done[i]:
                    if ix[i]>=L:done[i]=True;continue
                    texts[i].append(VOCAB[k]);done[i]=(VOCAB[k]==EOS)
                    if ix[i]+1<L:x[i,ix[i]+1]=k
            if all(done):break
        out.extend(texts)
    return out
def evaluate(m,rows):
    got=predict(m,rows);stats={};samples=[]
    for row,p in zip(rows,got):
        _,answer,domain,_=row;ok=verify(row,p)
        d=stats.setdefault(domain,{"cases":0,"canonical_exact":0,"verified":0,"bad_rejected":0})
        d["cases"]+=1;d["canonical_exact"]+=p==answer;d["verified"]+=ok;d["bad_rejected"]+=not ok
        if len(samples)<20 and not ok:samples.append({"domain":domain,"prompt":row[0],"predicted":p,"target":answer})
    return {"domains":stats,"rejected_examples":samples}
def fit(mode,seed,parts,outdir):
    torch.manual_seed(seed);m=Model(mode);opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    x,y=tensors(parts["train"]);rng=torch.Generator().manual_seed(seed+1)
    elapsed=0.;steps=0;best=float("inf");state=None;history=[]
    for epoch in range(1,EPOCHS+1):
        m.train()
        for ids in torch.randperm(len(x),generator=rng).split(B):
            start=time.perf_counter();opt.zero_grad(set_to_none=True)
            z=m(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(VOCAB)),y[ids].flatten(),ignore_index=-100,reduction="sum")
            loss=loss/(y[ids]!=-100).sum();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            elapsed+=time.perf_counter()-start;steps+=1
        loss=val(m,parts["validation"]);history.append({"epoch":epoch,"steps":steps,"validation_nll":loss,"seconds":elapsed})
        if loss<best:best=loss;state={k:v.detach().clone() for k,v in m.state_dict().items()};best_epoch=epoch
        if epoch==1 or epoch%5==0:print(mode,seed,epoch,round(elapsed,2),round(best,5),flush=True)
    m.load_state_dict(state);path=outdir/f"stem-proof-{mode}-{seed}.npz";np.savez_compressed(path,**{k:v.numpy() for k,v in state.items()})
    return {"parameters":sum(p.numel() for p in m.parameters()),"history":history,"best_epoch":best_epoch,"training_seconds":elapsed,"steps":steps,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"test":evaluate(m,parts["test"])}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    parts=dataset();assert all(verify(row,row[1]) for rows in parts.values() for row in rows)
    result={"scope":"Representative finite abstract algebra, finite topology, propositional logic, constructive elementary sequence convergence and finite-dimensional functional analysis. Train candidate certificate generation, not unrestricted formal theorem proving. Explicit checkers reject invalid proposed certificates. Independent exact algorithm with full object data can solve all cases.","sizes":{k:len(v) for k,v in parts.items()},"data_sha256":hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest(),"vocab":VOCAB,"seeds":{}}
    print("PROOF",result["sizes"],flush=True)
    for seed in (261253,261254):
        result["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            result["seeds"][str(seed)][mode]=fit(mode,seed,parts,a.checkpoint_dir);a.out.write_text(json.dumps(result,indent=2)+"\n")
