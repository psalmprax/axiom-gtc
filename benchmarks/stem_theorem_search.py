"""Neural-guided constructive proof search; independent typed proof terms + Lean export."""
import argparse,hashlib,itertools,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from axiom_gtc.hybrid_quantum_transformer import Block
from axiom_gtc.sparse_causal_quantum_ffn import SparseCausalQuantumFFN

I=lambda a,b:("I",a,b)
A=lambda a,b:("A",a,b)
O=lambda a,b:("O",a,b)
P,Q,R,S="P","Q","R","S"
FALSE="F"
ATOMS=(P,Q,R,S)
MAX_CONTEXT=12;L=64;B=16;EPOCHS=12;DEPTH=22
def ctor(f,k):return isinstance(f,tuple) and f[0]==k
def actions(ctx,g):
    acts=[]
    for i,h in enumerate(ctx):
        if h==g:acts.append(("exact",i))
        if h==FALSE:acts.append(("false",i))
    if ctor(g,"I"):acts.append(("intro",-1))
    if ctor(g,"A"):acts.append(("split",-1))
    for i,h in enumerate(ctx):
        if ctor(h,"I") and h[2]==g:acts.append(("apply",i))
    if len(ctx)<MAX_CONTEXT-1:
        for i,h in enumerate(ctx):
            if ctor(h,"A") and (h[1] not in ctx or h[2] not in ctx):acts.append(("expand",i))
            if ctor(h,"I") and h[1] in ctx and h[2] not in ctx:acts.append(("derive",i))
        for i,h in enumerate(ctx):
            if ctor(h,"O") and not(h[1] in ctx and h[2] in ctx):acts.append(("cases",i))
    if ctor(g,"O"):acts.extend([("left",-1),("right",-1)])
    return acts

def infer(t,ctx):
    """Independent structural type checker. No search oracle or model."""
    op=t[0]
    if op=="h":
        if type(t[1]) is not int or not 0<=t[1]<len(ctx):raise ValueError("unbound hyp")
        return ctx[t[1]]
    if op=="lam":return I(t[1],infer(t[2],ctx+(t[1],)))
    if op=="pair":return A(infer(t[1],ctx),infer(t[2],ctx))
    if op=="inl":return O(infer(t[1],ctx),t[2])
    if op=="inr":return O(t[1],infer(t[2],ctx))
    if op=="app":
        f=infer(t[1],ctx);a=infer(t[2],ctx)
        if not ctor(f,"I") or f[1]!=a:raise ValueError("bad application")
        return f[2]
    if op in ("fst","snd"):
        f=infer(t[1],ctx)
        if not ctor(f,"A"):raise ValueError("bad projection")
        return f[1 if op=="fst" else 2]
    if op=="let":return infer(t[2],ctx+(infer(t[1],ctx),))
    if op=="case":
        f=infer(t[1],ctx)
        if not ctor(f,"O"):raise ValueError("bad case")
        a=infer(t[2],ctx+(f[1],));b=infer(t[3],ctx+(f[2],))
        if a!=b:raise ValueError("case type mismatch")
        return a
    if op=="absurd":
        if infer(t[2],ctx)!=FALSE:raise ValueError("bad False elimination")
        return t[1]
    raise ValueError("unknown proof term")
def check(formula,term):
    try:return term is not None and infer(term,())==formula
    except (ValueError,TypeError,IndexError):return False

def search(formula,budget=256,rank=None):
    nodes=0
    def go(ctx,g,depth,path):
        nonlocal nodes
        key=(ctx,g)
        if depth<=0 or key in path or len(ctx)>MAX_CONTEXT or nodes>=budget:return None
        nodes+=1;avail=actions(ctx,g)
        if rank is not None:avail=rank(ctx,g,avail)
        path=path|{key}
        def sub(c,h):return go(c,h,depth-1,path)
        for act in avail:
            op,i=act;trace=[(ctx,g,act)];term=None
            if op=="exact":term=("h",i)
            elif op=="false":term=("absurd",g,("h",i))
            elif op=="intro":
                u=sub(ctx+(g[1],),g[2])
                if u:term=("lam",g[1],u[0]);trace+=u[1]
            elif op=="split":
                u=sub(ctx,g[1]);w=sub(ctx,g[2]) if u else None
                if u and w:term=("pair",u[0],w[0]);trace+=u[1]+w[1]
            elif op=="apply":
                u=sub(ctx,ctx[i][1])
                if u:term=("app",("h",i),u[0]);trace+=u[1]
            elif op=="expand":
                h=ctx[i];u=sub(ctx+(h[1],h[2]),g)
                if u:term=("let",("fst",("h",i)),("let",("snd",("h",i)),u[0]));trace+=u[1]
            elif op=="derive":
                h=ctx[i];j=ctx.index(h[1]);u=sub(ctx+(h[2],),g)
                if u:term=("let",("app",("h",i),("h",j)),u[0]);trace+=u[1]
            elif op=="cases":
                h=ctx[i];u=sub(ctx+(h[1],),g);w=sub(ctx+(h[2],),g) if u else None
                if u and w:term=("case",("h",i),u[0],w[0]);trace+=u[1]+w[1]
            elif op in ("left","right"):
                u=sub(ctx,g[1 if op=="left" else 2])
                if u:term=("inl",u[0],g[2]) if op=="left" else ("inr",g[1],u[0]);trace+=u[1]
            if term is not None:return term,trace
            if nodes>=budget:break
        return None
    r=go((),formula,DEPTH,set())
    return (r[0],r[1],nodes) if r else (None,[],nodes)

TRAIN_TEMPLATES=[
 lambda a,b,c,d:I(a,a),
 lambda a,b,c,d:I(A(a,b),a),
 lambda a,b,c,d:I(A(a,b),b),
 lambda a,b,c,d:I(a,I(b,A(a,b))),
 lambda a,b,c,d:I(a,O(a,b)),
 lambda a,b,c,d:I(b,O(a,b)),
 lambda a,b,c,d:I(I(a,b),I(a,b)),
 lambda a,b,c,d:I(I(a,b),I(I(b,c),I(a,c))),
 lambda a,b,c,d:I(A(a,b),A(b,a)),
 lambda a,b,c,d:I(I(a,c),I(I(b,c),I(O(a,b),c))),
 lambda a,b,c,d:I(FALSE,a)]
TEST_TEMPLATES=[
 lambda a,b,c,d:I(A(a,A(b,c)),A(c,a)),
 lambda a,b,c,d:I(I(a,b),I(I(b,c),I(I(c,d),I(a,d)))),
 lambda a,b,c,d:I(I(A(a,b),c),I(a,I(b,c))),
 lambda a,b,c,d:I(I(a,I(b,c)),I(A(a,b),c)),
 lambda a,b,c,d:I(O(a,b),O(b,a)),
 lambda a,b,c,d:I(A(a,O(b,c)),O(A(a,b),A(a,c))),
 lambda a,b,c,d:I(I(a,b),I(I(c,d),I(O(a,c),O(b,d)))),
 lambda a,b,c,d:I(I(a,b),I(I(a,c),I(a,A(b,c)))),
 lambda a,b,c,d:I(I(a,b),I(I(a,I(b,c)),I(a,c))),
 lambda a,b,c,d:I(I(a,FALSE),I(A(a,b),c)),
 lambda a,b,c,d:I(I(a,b),I(I(c,d),I(A(a,c),A(b,d)))),
 lambda a,b,c,d:I(I(O(a,b),c),I(a,c))]
def formula_tokens(f):return [f] if isinstance(f,str) else [f[0]]+formula_tokens(f[1])+formula_tokens(f[2])
def encode(ctx,g):
    return ["goal"]+formula_tokens(g)+["ctx"]+[t for h in ctx for t in (["hyp"]+formula_tokens(h))]+["end"]
VOCAB=["PAD","goal","ctx","hyp","end","I","A","O","F",*ATOMS];IDX={t:i for i,t in enumerate(VOCAB)}
ACTION_LIST=[(k,-1) for k in ("intro","split","left","right")]+[(k,i) for k in ("exact","false","apply","expand","derive","cases") for i in range(MAX_CONTEXT)]
AI={a:i for i,a in enumerate(ACTION_LIST)}
def dataset():
    rng=random.Random(261260);seen=set();out={k:[] for k in ("train","validation","test")}
    def atom(depth):
        if depth==0 or rng.random()<.7:return rng.choice(ATOMS)
        return rng.choice((I,A,O))(atom(depth-1),atom(depth-1))
    for name,n,templates,depth in (("train",260,TRAIN_TEMPLATES,1),("validation",65,TRAIN_TEMPLATES,1),("test",132,TEST_TEMPLATES,1)):
        j=0
        while len(out[name])<n and j<20000:
            j+=1;k=rng.randrange(len(templates));f=templates[k](*(atom(depth) for _ in range(4)))
            if f in seen or len(formula_tokens(f))>42:continue
            t,tr,nodes=search(f,2048)
            if not check(f,t):continue
            seen.add(f);out[name].append((f,k,t,tr))
        assert len(out[name])==n,(name,len(out[name]))
    # Negative classically invalid controls, plus excluded middle and Peirce forms.
    negatives=[]
    def ev(f,env):
        if isinstance(f,str):return False if f==FALSE else env[f]
        a,b=ev(f[1],env),ev(f[2],env)
        return (not a or b) if f[0]=="I" else a and b if f[0]=="A" else a or b
    while len(negatives)<48:
        f=atom(3)
        if f in seen or f in negatives:continue
        if not all(ev(f,dict(zip(ATOMS,v))) for v in itertools.product((False,True),repeat=4)):negatives.append(f)
    negatives += [O(a,I(a,FALSE)) for a in ATOMS]+[I(I(I(a,b),a),a) for a,b in itertools.permutations(ATOMS,2)]
    out["negative"]=negatives
    return out

class Ranker(nn.Module):
    def __init__(self,mode):
        super().__init__();d=32;self.token=nn.Embedding(len(VOCAB),d);self.pos=nn.Embedding(L,d)
        self.block1=Block(d,4,nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.Linear(64,d)))
        self.block2=Block(d,4,nn.Identity());self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,len(ACTION_LIST))
        self.block2.ffn=SparseCausalQuantumFFN(d,4) if mode=="hybrid" else nn.Sequential(nn.Linear(d,11),nn.GELU(),nn.Linear(11,d))
    def forward(self,t,length):
        x=self.token(t)+self.pos(torch.arange(t.shape[1],device=t.device))[None,:,:]
        x=self.norm(self.block2(self.block1(x)))
        return self.head(x[torch.arange(len(x)),length-1])
def examples(rows):
    out=[]
    for f,k,t,tr in rows:
        for ctx,g,a in tr:
            tokens=encode(ctx,g)
            if len(tokens)<=L and a in AI:out.append((tokens,AI[a]))
    return out
def batch(ex):
    lengths=torch.tensor([len(t) for t,y in ex]);x=torch.zeros((len(ex),int(lengths.max())),dtype=torch.long)
    for i,(t,y) in enumerate(ex):x[i,:len(t)]=torch.tensor([IDX[z] for z in t])
    return x,lengths,torch.tensor([y for t,y in ex])
@torch.no_grad()
def validation(m,ex):
    m.eval();total=0.;correct=0
    for i in range(0,len(ex),B):
        x,n,y=batch(ex[i:i+B]);z=m(x,n);total+=float(F.cross_entropy(z,y,reduction="sum"));correct+=int((z.argmax(1)==y).sum())
    return total/len(ex),correct/len(ex)
def scorer(m):
    cache={}
    @torch.no_grad()
    def rank(ctx,g,avail):
        if len(avail)<2:return avail
        key=(ctx,g)
        if key not in cache:
            tokens=encode(ctx,g)
            if len(tokens)>L:return avail
            x,n,_=batch([(tokens,0)]);cache[key]=m(x,n)[0].tolist()
        s=cache[key];return sorted(avail,key=lambda a:-s[AI[a]])
    return rank,cache

def evaluate(m,parts):
    m.eval();rank,cache=scorer(m);report={};terms={}
    for name,rows in (("heldout",[r[0] for r in parts["test"]]),("negative",parts["negative"])):
        solved=0;nodes=0;proofs=[];start=time.perf_counter()
        for f in rows:
            t,tr,n=search(f,128,rank);nodes+=n
            if t:
                assert check(f,t);solved+=1;proofs.append((f,t))
        report[name]={"cases":len(rows),"proved":solved,"nodes":nodes,"seconds":time.perf_counter()-start}
        terms[name]=proofs
    report["scored_states"]=len(cache);return report,terms

def fit(mode,seed,parts,outdir):
    torch.manual_seed(seed);m=Ranker(mode);opt=torch.optim.AdamW(m.parameters(),lr=.0025)
    train=examples(parts["train"]);va=examples(parts["validation"]);rng=random.Random(seed)
    best=float("inf");state=None;history=[];steps=0;elapsed=0.
    for epoch in range(1,EPOCHS+1):
        m.train();indices=list(range(len(train)));rng.shuffle(indices)
        for lo in range(0,len(indices),B):
            x,n,y=batch([train[i] for i in indices[lo:lo+B]])
            start=time.perf_counter();opt.zero_grad(set_to_none=True);z=m(x,n);loss=F.cross_entropy(z,y);loss.backward();opt.step();elapsed+=time.perf_counter()-start;steps+=1
        loss,acc=validation(m,va);history.append({"epoch":epoch,"validation_nll":loss,"validation_action_accuracy":acc,"seconds":elapsed,"steps":steps})
        if loss<best:best=loss;state={k:v.detach().clone() for k,v in m.state_dict().items()};best_epoch=epoch
        if epoch==1 or epoch%4==0:print(mode,seed,epoch,round(elapsed,2),round(best,4),flush=True)
    m.load_state_dict(state);path=outdir/f"stem-theorem-{mode}-{seed}.npz";np.savez_compressed(path,**{k:v.numpy() for k,v in state.items()})
    report,proofs=evaluate(m,parts)
    return {"parameters":sum(p.numel() for p in m.parameters()),"history":history,"best_epoch":best_epoch,"training_seconds":elapsed,"steps":steps,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"search":report},proofs

def baseline(parts):
    report={};proofs={}
    for name,rows in (("heldout",[r[0] for r in parts["test"]]),("negative",parts["negative"])):
        nodes=0;out=[];start=time.perf_counter()
        for f in rows:
            t,tr,n=search(f,128);nodes+=n
            if t:assert check(f,t);out.append((f,t))
        report[name]={"cases":len(rows),"proved":len(out),"nodes":nodes,"seconds":time.perf_counter()-start};proofs[name]=out
    return report,proofs
def lean_formula(f):
    if isinstance(f,str):return "False" if f==FALSE else f
    return "("+lean_formula(f[1])+{"I":" → ","A":" ∧ ","O":" ∨ "}[f[0]]+lean_formula(f[2])+")"
def lean_term(t,ctx):
    op=t[0]
    if op=="h":return f"h{t[1]}"
    n=len(ctx)
    if op=="lam":return f"(fun (h{n} : {lean_formula(t[1])}) => {lean_term(t[2],ctx+(t[1],))})"
    if op=="pair":return f"(And.intro {lean_term(t[1],ctx)} {lean_term(t[2],ctx)})"
    if op=="inl":return f"(@Or.inl {lean_formula(infer(t[1],ctx))} {lean_formula(t[2])} {lean_term(t[1],ctx)})"
    if op=="inr":return f"(@Or.inr {lean_formula(t[1])} {lean_formula(infer(t[2],ctx))} {lean_term(t[2],ctx)})"
    if op=="app":return f"({lean_term(t[1],ctx)} {lean_term(t[2],ctx)})"
    if op in ("fst","snd"):return f"(And.{ 'left' if op=='fst' else 'right'} {lean_term(t[1],ctx)})"
    if op=="let":
        typ=infer(t[1],ctx);return f"(let h{n} : {lean_formula(typ)} := {lean_term(t[1],ctx)}; {lean_term(t[2],ctx+(typ,))})"
    if op=="case":
        typ=infer(t[1],ctx)
        return f"(Or.elim {lean_term(t[1],ctx)} (fun (h{n} : {lean_formula(typ[1])}) => {lean_term(t[2],ctx+(typ[1],))}) (fun (h{n} : {lean_formula(typ[2])}) => {lean_term(t[3],ctx+(typ[2],))}))"
    if op=="absurd":return f"(@False.elim {lean_formula(t[1])} {lean_term(t[2],ctx)})"
    raise ValueError(op)
def export_lean(proofs,path):
    lines=["set_option autoImplicit false","set_option linter.unusedVariables false","set_option warningAsError true"]
    count=0
    for name,sets in proofs.items():
        for f,t in sets["heldout"]:
            assert check(f,t)
            lines.append(f"theorem {name.replace('-','_')}_{count} (P Q R S : Prop) : {lean_formula(f)} := {lean_term(t,())}")
            count+=1
    path.write_text("\n".join(lines)+"\n")
    return count

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    parts=dataset();base,proof=baseline(parts);proofs={"baseline":proof}
    result={"scope":"Constructive propositional theorem search, explicit natural-deduction proof terms, proof-action ranking learned from training search traces. Heldout template combinations, negative controls including nonconstructive classically-valid formulas. Equal depth/node caps, independent term type checker and Lean export, no full theorem proving or quantum advantage claim.","sizes":{k:len(v) for k,v in parts.items()},"train_states":len(examples(parts["train"])),"validation_states":len(examples(parts["validation"])),"data_sha256":hashlib.sha256(json.dumps(parts).encode()).hexdigest(),"baseline":base,"seeds":{}}
    print("THEOREMS",result["sizes"],result["train_states"],base,flush=True)
    for seed in (261260,261261):
        result["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            run,terms=fit(mode,seed,parts,a.checkpoint_dir);result["seeds"][str(seed)][mode]=run;proofs[f"{mode}-{seed}"]=terms
            result["lean_theorems_exported"]=export_lean(proofs,a.lean_out)
            a.out.write_text(json.dumps(result,indent=2)+"\n")
