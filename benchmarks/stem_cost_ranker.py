"""Candidate-conditioned proof-action cost learning with invariant structural features."""
import argparse,hashlib,itertools,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import stem_theorem_search as t
import stem_theorem_profiles as old
from axiom_gtc.native_torch_quantum_features import NativeTorchQuantumFeatures

TYPES=("exact","false","intro","split","apply","expand","derive","cases","left","right")
def rollout(ctx0,g0,budget=128,rank=None,force=None):
    nodes=0
    def go(ctx,g,depth,path):
        nonlocal nodes
        key=(ctx,g)
        if depth<=0 or key in path or len(ctx)>t.MAX_CONTEXT or nodes>=budget:return None
        nodes+=1;avail=t.actions(ctx,g)
        if force is not None and depth==t.DEPTH:avail=[force] if force in avail else []
        elif rank is not None:avail=rank(ctx,g,avail)
        path=path|{key}
        def sub(c,h):return go(c,h,depth-1,path)
        for act in avail:
            op,i=act;term=None
            if op=="exact":term=("h",i)
            elif op=="false":term=("absurd",g,("h",i))
            elif op=="intro":
                u=sub(ctx+(g[1],),g[2])
                if u:term=("lam",g[1],u)
            elif op=="split":
                u=sub(ctx,g[1]);w=sub(ctx,g[2]) if u else None
                if u and w:term=("pair",u,w)
            elif op=="apply":
                u=sub(ctx,ctx[i][1])
                if u:term=("app",("h",i),u)
            elif op=="expand":
                h=ctx[i];u=sub(ctx+(h[1],h[2]),g)
                if u:term=("let",("fst",("h",i)),("let",("snd",("h",i)),u))
            elif op=="derive":
                h=ctx[i];j=ctx.index(h[1]);u=sub(ctx+(h[2],),g)
                if u:term=("let",("app",("h",i),("h",j)),u)
            elif op=="cases":
                h=ctx[i];u=sub(ctx+(h[1],),g);w=sub(ctx+(h[2],),g) if u else None
                if u and w:term=("case",("h",i),u,w)
            elif op in ("left","right"):
                u=sub(ctx,g[1 if op=="left" else 2])
                if u:term=("inl",u,g[2]) if op=="left" else ("inr",g[1],u)
            if term is not None:return term
            if nodes>=budget:break
        return None
    proof=go(ctx0,g0,t.DEPTH,set())
    if proof is not None:assert t.infer(proof,ctx0)==g0
    return proof,nodes

def size(f):return 1 if isinstance(f,str) else 1+size(f[1])+size(f[2])
def depth(f):return 1 if isinstance(f,str) else 1+max(depth(f[1]),depth(f[2]))
def atoms(f):return {f} if isinstance(f,str) else atoms(f[1])|atoms(f[2])
def closure(ctx):
    """Finite syntactic forward facts, conjunction and modus ponens only."""
    s=set(ctx)
    while True:
        extra=set()
        for h in s:
            if t.ctor(h,"A"):extra.update(h[1:])
            if t.ctor(h,"I") and h[1] in s:extra.add(h[2])
        if extra<=s:return s
        s|=extra
def children(ctx,g,a):
    op,i=a
    if op in ("exact","false"):return []
    if op=="intro":return [(ctx+(g[1],),g[2])]
    if op=="split":return [(ctx,g[1]),(ctx,g[2])]
    if op=="apply":return [(ctx,ctx[i][1])]
    if op=="expand":return [(ctx+(ctx[i][1],ctx[i][2]),g)]
    if op=="derive":return [(ctx+(ctx[i][2],),g)]
    if op=="cases":return [(ctx+(ctx[i][1],),g),(ctx+(ctx[i][2],),g)]
    if op=="left":return [(ctx,g[1])]
    if op=="right":return [(ctx,g[2])]
    raise ValueError(op)
def shape(f):
    return [float(isinstance(f,str)),float(t.ctor(f,"I")),float(t.ctor(f,"A")),float(t.ctor(f,"O")),size(f)/32,depth(f)/12]
def facts(ctx,g):
    s=closure(ctx);ga=atoms(g)
    return [float(g in ctx),float(g in s),float(t.FALSE in s),sum(t.ctor(h,"I") and h[2]==g for h in s)/12,
            len(s)/24,sum(bool(ga&atoms(h)) for h in s)/24,len(ctx)/12,*shape(g)]
def features(ctx,g,a):
    op,i=a;h=ctx[i] if i>=0 else None;ch=children(ctx,g,a)
    v=[float(op==k) for k in TYPES]+facts(ctx,g)
    v+=shape(h) if h is not None else [0.]*6
    v += [len(ch)/2,sum(size(f) for _,f in ch)/64,
          sum(f in closure(c) for c,f in ch)/2,
          sum(f not in closure(c) and t.FALSE not in closure(c) for c,f in ch)/2]
    cf=[facts(c,f) for c,f in ch]
    # Child aggregates are invariant to order of context and symmetric branch order.
    dim=len(facts(ctx,g))
    v += [sum(x[j] for x in cf)/max(1,len(cf)) for j in range(dim)]
    v += [max((x[j] for x in cf),default=0.) for j in range(dim)]
    return v

def canonical_state(ctx,g):
    # Canonical alpha-renaming and multiset ordering, without goal labels.
    keys=[]
    def ren(f,m):
        if isinstance(f,str):return m.get(f,f)
        return f[0]+"("+ren(f[1],m)+","+ren(f[2],m)+")"
    for perm in itertools.permutations(t.ATOMS):
        m=dict(zip(t.ATOMS,perm));keys.append(ren(g,m)+"|"+";".join(sorted(ren(h,m) for h in ctx)))
    return min(keys)
def labels(rows,excluded=None,canonical=False):
    seen=set() if excluded is None else set(excluded);ex=[];states=0;success=0
    for f,k,term,tr in rows:
        for ctx,g,_ in tr:
            key=canonical_state(ctx,g) if canonical else (ctx,g)
            if key in seen:continue
            seen.add(key);aa=t.actions(ctx,g)
            if len(aa)<2:continue
            cand=[]
            for a in aa:
                proof,n=rollout(ctx,g,96,old.heuristic,a)
                cand.append((features(ctx,g,a),n if proof is not None else 384,proof is not None))
            if len({v[1] for v in cand})<2:continue
            states+=1;success+=sum(c[2] for c in cand);ex.append(cand)
    return ex,seen,{"states":states,"candidate_rollouts":sum(len(c) for c in ex),"successful_rollouts":success}
def pairs(ex):
    rows=[]
    for group in ex:
        for a,b in itertools.combinations(group,2):
            if a[1]==b[1]:continue
            good,bad=(a,b) if a[1]<b[1] else (b,a)
            rows.append((good[0],bad[0],math.log1p(good[1]),math.log1p(bad[1])))
    return rows

class Model(nn.Module):
    def __init__(self,mode,n):
        super().__init__();self.body=nn.Sequential(nn.Linear(n,32),nn.GELU(),nn.Linear(32,8),nn.Tanh())
        self.quantum=NativeTorchQuantumFeatures() if mode=="hybrid" else nn.Sequential(nn.Linear(8,4),nn.GELU())
        self.head=nn.Linear(23 if mode=="hybrid" else 4,1)
    def forward(self,x):return self.head(self.quantum(self.body(x))).squeeze(-1)
def tensors(rows):
    a,b,u,v=zip(*rows);return torch.tensor(a,dtype=torch.float32),torch.tensor(b,dtype=torch.float32),torch.tensor(u,dtype=torch.float32),torch.tensor(v,dtype=torch.float32)
@torch.no_grad()
def val(m,rows):
    m.eval();a,b,u,v=rows;out=[];truth=0
    for i in range(0,len(a),128):
        sa=m(a[i:i+128]);sb=m(b[i:i+128]);out.append(F.softplus(sb-sa));truth+=int((sa>sb).sum())
    return float(torch.cat(out).mean()),truth/len(a)
def fit(mode,seed,tr,va,outdir):
    torch.manual_seed(seed);m=Model(mode,tr[0].shape[1]);opt=torch.optim.AdamW(m.parameters(),lr=.002);rng=torch.Generator().manual_seed(seed+1)
    history=[];best=float("inf");state=None;elapsed=0.;steps=0
    a,b,u,v=tr
    for epoch in range(1,41):
        m.train()
        for ids in torch.randperm(len(a),generator=rng).split(128):
            start=time.perf_counter();opt.zero_grad(set_to_none=True);sa=m(a[ids]);sb=m(b[ids])
            loss=F.softplus(sb-sa).mean()+.1*(F.smooth_l1_loss(sa,-u[ids])+F.smooth_l1_loss(sb,-v[ids]))
            loss.backward();opt.step();elapsed+=time.perf_counter()-start;steps+=1
        loss,acc=val(m,va);history.append({"epoch":epoch,"validation_pair_loss":loss,"validation_pair_accuracy":acc,"seconds":elapsed,"steps":steps})
        if loss<best:best=loss;state={k:v.detach().clone() for k,v in m.state_dict().items()};best_epoch=epoch
        if epoch%10==0:print(mode,seed,epoch,round(elapsed,2),round(acc,4),flush=True)
    m.load_state_dict(state);path=outdir/f"stem-cost-{mode}-{seed}.npz";np.savez_compressed(path,**{k:v.numpy() for k,v in state.items()})
    return m,{"parameters":sum(p.numel() for p in m.parameters()),"history":history,"best_epoch":best_epoch,"training_seconds":elapsed,"steps":steps,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

def tier(a):
    op=a[0]
    return {"exact":0,"false":0,"intro":1,"split":1,"expand":2,"derive":2}.get(op,3)
def heuristic(ctx,g,aa):
    def key(a):
        ch=children(ctx,g,a);unclosed=sum(h not in closure(c) and t.FALSE not in closure(c) for c,h in ch)
        return (tier(a),unclosed,sum(size(h) for c,h in ch),len(ch))
    return sorted(aa,key=key)
def scorer(m,guard):
    m.eval();cache={}
    @torch.no_grad()
    def rank(ctx,g,aa):
        if len(aa)<2:return aa
        key=(ctx,g,tuple(aa))
        if key not in cache:
            x=torch.tensor([features(ctx,g,a) for a in aa],dtype=torch.float32);cache[key]=m(x).tolist()
        s=cache[key]
        return [aa[i] for i in sorted(range(len(aa)),key=lambda i:(tier(aa[i]) if guard else int(tier(aa[i])!=0),-s[i]))]
    return rank,cache

FRESH=[
lambda a,b,c,d:t.I(t.A(t.I(a,b),t.I(b,c)),t.I(a,c)),
lambda a,b,c,d:t.I(t.A(t.O(a,b),t.A(t.I(a,c),t.I(b,c))),c),
lambda a,b,c,d:t.I(t.O(t.A(a,b),t.A(c,d)),t.A(t.O(a,c),t.O(b,d))),
lambda a,b,c,d:t.I(t.I(a,b),t.I(t.I(a,c),t.I(t.I(t.A(b,c),d),t.I(a,d)))),
lambda a,b,c,d:t.I(t.A(t.I(a,t.FALSE),t.O(a,b)),b),
lambda a,b,c,d:t.I(t.I(a,b),t.I(t.I(b,t.FALSE),t.I(t.O(a,c),c))),
lambda a,b,c,d:t.I(t.I(a,t.I(b,c)),t.I(t.I(a,b),t.I(a,c))),
lambda a,b,c,d:t.I(t.I(a,b),t.I(t.I(c,a),t.I(t.I(b,d),t.I(c,d)))),
lambda a,b,c,d:t.I(t.I(t.I(a,b),c),t.I(b,c)),
lambda a,b,c,d:t.I(t.I(a,b),t.I(t.I(b,c),t.I(t.A(a,d),t.A(c,d)))),
lambda a,b,c,d:t.I(t.I(t.A(a,b),c),t.I(t.I(c,d),t.I(a,t.I(b,d)))),
lambda a,b,c,d:t.I(t.I(a,b),t.I(t.I(b,c),t.I(t.I(c,d),t.I(t.O(a,a),d))))]
def fresh(parts,seed=261264,exclude=(),strict=False):
    rng=random.Random(seed);seen={r[0] for k in ("train","validation","test") for r in parts[k]}|set(exclude);out=[]
    canonical_seen={canonical_state((),f) for f in seen} if strict else set()
    def f(depth):
        if depth==0 or rng.random()<.7:return rng.choice(t.ATOMS)
        return rng.choice((t.I,t.A,t.O))(f(depth-1),f(depth-1))
    for _ in range(20000):
        goal=rng.choice(FRESH)(*(f(1) for i in range(4)))
        if goal in seen or len(t.formula_tokens(goal))>42:continue
        if strict and canonical_state((),goal) in canonical_seen:continue
        proof,n=rollout((),goal,2048,old.heuristic)
        if proof is None:continue
        seen.add(goal);out.append(goal)
        if strict:canonical_seen.add(canonical_state((),goal))
        if len(out)==120:return out
    raise ValueError("fresh set incomplete")
def panel(rows,rank,cap=128,terms=None):
    solved=0;nodes=0;failnodes=0;start=time.perf_counter()
    for f in rows:
        proof,n=rollout((),f,cap,rank);nodes+=n
        if proof is not None:
            solved+=1;assert t.check(f,proof)
            if terms is not None:terms.append((f,proof))
        else:failnodes+=n
    return {"cases":len(rows),"proved":solved,"nodes":nodes,"failed_nodes":failnodes,"seconds":time.perf_counter()-start}
def evaluate(rows,rank,proofs):
    return {k:{str(cap):panel(v,rank,cap,proofs if k=="fresh" and cap==128 else None) for cap in ((32,64,128) if k!="negative" else (128,))} for k,v in rows.items()}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);p.add_argument("--canonical",action="store_true");a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    parts=t.dataset();tr,seen,trmeta=labels(parts["train"],canonical=a.canonical);va,_,vameta=labels(parts["validation"],seen,canonical=a.canonical);trp=pairs(tr);vap=pairs(va)
    new=fresh(parts,261266,fresh(parts)) if a.canonical else fresh(parts)
    train=tensors(trp);valid=tensors(vap);rows={"historical":[r[0] for r in parts["test"]],"fresh":new,"negative":parts["negative"]}
    out={"scope":"Candidate-conditioned invariant structural features; supervised pairwise action ranking from bounded exact forced-action rollouts, not imitation of a single proof. Rollout failure means not found within cap, not logical impossibility. Fresh withheld theorem templates, compare fixed structural and closure heuristic at equal expansion budgets. Proofs remain independently checked. Hybrid uses real simulated 8q native feature circuit, not pure end-to-end LLM.","canonical_state_dedup":a.canonical,"fresh_seed":261266 if a.canonical else 261264,"train":{**trmeta,"pairs":len(trp)},"validation":{**vameta,"pairs":len(vap)},"feature_dims":train[0].shape[1],"fresh_sha256":hashlib.sha256(json.dumps(rows["fresh"]).encode()).hexdigest(),"seeds":{}}
    proofs={"structural":{"heldout":[]},"heuristic":{"heldout":[]}}
    out["structural"]=evaluate(rows,old.heuristic,proofs["structural"]["heldout"]);out["heuristic"]=evaluate(rows,heuristic,proofs["heuristic"]["heldout"])
    print("COST DATA",out["train"],out["validation"],out["structural"]["fresh"],out["heuristic"]["fresh"],flush=True)
    for seed in (261264,261265):
        out["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            m,r=fit(mode,seed,train,valid,a.checkpoint_dir)
            for guard in (True,False):
                rank,cache=scorer(m,guard);key=f"{mode}-{seed}-{int(guard)}";proofs[key]={"heldout":[]}
                r["guarded" if guard else "global"]=evaluate(rows,rank,proofs[key]["heldout"])
            out["seeds"][str(seed)][mode]=r
            out["lean_theorems_exported"]=t.export_lean(proofs,a.lean_out)
            a.out.write_text(json.dumps(out,indent=2)+"\n")
