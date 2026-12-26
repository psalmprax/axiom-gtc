"""Learn local symbolic differentiation rewrites and apply to unseen trees."""
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import sympy as sp
import torch
from torch import nn
from torch.nn import functional as F
from axiom_gtc.hybrid_quantum_transformer import Block
from axiom_gtc.sparse_causal_quantum_ffn import SparseCausalQuantumFFN

RULES={
 "const":"0","var_same":"1","var_other":"0",
 "add":"du dv +","sub":"du dv -","mul":"du v * u dv * +",
 "div":"du v * u dv * - v 2 pow /","pow":"n u n 1 - pow * du *",
 "sin":"u cos du *","cos":"u sin -1 * du *","exp":"u exp du *","log":"du u /",
}
VOCAB=sorted(set(RULES)|{t for r in RULES.values() for t in r.split()}|{"PAD","EOS","D","x","y","given","rule"})
IDX={t:i for i,t in enumerate(VOCAB)};PAD=IDX["PAD"];L=24;B=24
def data():
    return [(["D",var,"given",node,"rule"],r.split()+["EOS"]) for var in ("x","y") for node,r in RULES.items()]
class Model(nn.Module):
    def __init__(self,mode):
        super().__init__();d=32;self.token=nn.Embedding(len(VOCAB),d);self.pos=nn.Embedding(L,d)
        self.block1=Block(d,4,nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.Linear(64,d)))
        self.block2=Block(d,4,nn.Identity());self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,len(VOCAB))
        self.block2.ffn=SparseCausalQuantumFFN(d,4) if mode=="hybrid" else nn.Sequential(nn.Linear(d,11),nn.GELU(),nn.Linear(11,d))
    def forward(self,t):
        x=self.token(t)+self.pos(torch.arange(t.shape[1],device=t.device))[None,:,:]
        return self.head(self.norm(self.block2(self.block1(x))))
def tensors():
    rows=data();x=torch.full((len(rows),L),PAD,dtype=torch.long);y=torch.full_like(x,-100)
    for i,(prompt,answer) in enumerate(rows):
        seq=torch.tensor([IDX[t] for t in prompt+answer]);x[i,:len(seq)-1]=seq[:-1];y[i,len(prompt)-1:len(seq)-1]=seq[len(prompt):]
    return x,y
@torch.no_grad()
def inferred(m):
    m.eval();rows=data();x=torch.full((len(rows),L),PAD,dtype=torch.long)
    x[:,:5]=torch.tensor([[IDX[t] for t in r[0]] for r in rows]);out=[[] for _ in rows];done=[False]*len(rows)
    for j in range(14):
        nxt=m(x)[:,4+j].argmax(-1)
        for i,k in enumerate(nxt.tolist()):
            if not done[i]:out[i].append(VOCAB[k]);done[i]=(VOCAB[k]=="EOS");x[i,5+j]=k
        if all(done):break
    return {(r[0][1],r[0][3]):p for r,p in zip(rows,out)}
def template(plan,env):
    if not plan or plan[-1]!="EOS":return None
    stack=[]
    try:
        for t in plan[:-1]:
            if t in env:stack.append(env[t]);continue
            if t in ("0","1","2","-1"):stack.append(sp.Integer(t));continue
            if t in ("sin","cos","exp","log"):
                if not stack:return None
                stack.append({"sin":sp.sin,"cos":sp.cos,"exp":sp.exp,"log":sp.log}[t](stack.pop()));continue
            if t not in ("+","-","*","/","pow") or len(stack)<2:return None
            b,a=stack.pop(),stack.pop()
            stack.append(a+b if t=="+" else a-b if t=="-" else a*b if t=="*" else a/b if t=="/" else a**b)
        return stack[0] if len(stack)==1 else None
    except (ValueError,TypeError,ZeroDivisionError):return None
def expr(tree):
    node=tree[0]
    if node=="const":return sp.Integer(tree[1])
    if node=="var":return sp.Symbol(tree[1],real=True)
    u=expr(tree[1])
    if node=="pow":return u**tree[2]
    if node in ("sin","cos","exp","log"):return {"sin":sp.sin,"cos":sp.cos,"exp":sp.exp,"log":sp.log}[node](u)
    v=expr(tree[2]);return u+v if node=="add" else u-v if node=="sub" else u*v if node=="mul" else u/v
def derive(tree,var,rules):
    node=tree[0]
    if node=="const":return template(rules[var,"const"],{})
    if node=="var":return template(rules[var,"var_same" if tree[1]==var else "var_other"],{})
    u=expr(tree[1]);du=derive(tree[1],var,rules)
    if du is None:return None
    env={"u":u,"du":du}
    if node=="pow":env["n"]=sp.Integer(tree[2])
    if node in ("add","sub","mul","div"):
        env["v"]=expr(tree[2]);env["dv"]=derive(tree[2],var,rules)
        if env["dv"] is None:return None
    return template(rules[var,node],env)
def trees():
    rng=random.Random(261250)
    def make(depth):
        if not depth or rng.random()<.25:return ("var",rng.choice(["x","y"])) if rng.random()<.7 else ("const",rng.randint(1,5))
        n=rng.choice(["add","sub","mul","div","pow","sin","cos","exp","log"])
        u=make(depth-1)
        if n=="pow":return (n,u,rng.randint(1,4))
        if n in ("sin","cos","exp"):return (n,u)
        if n=="log":return (n,("add",("const",1),("pow",u,2)))
        v=make(depth-1)
        if n=="div":v=("add",("const",1),("pow",v,2))
        return (n,u,v)
    return [(depth,make(depth),rng.choice(["x","y"])) for depth in (2,3,4,5) for _ in range(24)]
def panel(rules):
    out={}
    for depth,t,var in trees():
        d=out.setdefault(str(depth),{"cases":0,"exact":0,"abstained":0})
        d["cases"]+=1;got=derive(t,var,rules)
        if got is None:d["abstained"]+=1;continue
        truth=sp.diff(expr(t),sp.Symbol(var,real=True))
        # Structural equivalence usually cancels immediately; rational simplification as fallback.
        delta=got-truth
        d["exact"]+=delta==0 or sp.simplify(delta)==0
    return out

def fit(mode,seed,outdir):
    torch.manual_seed(seed);m=Model(mode);opt=torch.optim.AdamW(m.parameters(),lr=.004);x,y=tensors();elapsed=0.;best=-1;state=None;history=[]
    for epoch in range(1,301):
        m.train();t=time.perf_counter();opt.zero_grad(set_to_none=True);z=m(x);loss=F.cross_entropy(z.reshape(-1,len(VOCAB)),y.flatten(),ignore_index=-100);loss.backward();opt.step();elapsed+=time.perf_counter()-t
        if epoch%10==0:
            preds=inferred(m);exact=sum(preds[r[0][1],r[0][3]]==r[1] for r in data());history.append({"epoch":epoch,"local_exact":exact,"seconds":elapsed})
            if exact>best:best=exact;state={k:v.detach().clone() for k,v in m.state_dict().items()}
            if epoch%50==0 or exact==len(data()):print("REWRITE",mode,seed,epoch,exact,flush=True)
            if exact==len(data()):break
    m.load_state_dict(state);path=outdir/f"stem-calculus-rule-{mode}-{seed}.npz";np.savez_compressed(path,**{k:v.numpy() for k,v in state.items()})
    return {"parameters":sum(p.numel() for p in m.parameters()),"history":history,"best_local_exact":best,"local_cases":len(data()),"training_seconds":elapsed,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"unseen_trees":panel(inferred(m))}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    results={"scope":"Finite complete symbolic differentiation rule prompts; trained model emits local rewrite programs. Recursive host applies those predictions to unseen expression trees; SymPy diff only independent verifier. Does not learn integrals, proofs or new rules outside known local training vocabulary.","seeds":{}}
    for seed in (261250,261251):
        results["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            results["seeds"][str(seed)][mode]=fit(mode,seed,a.checkpoint_dir);a.out.write_text(json.dumps(results,indent=2)+"\n")
