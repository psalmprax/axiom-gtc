"""Learn local Boolean and decimal comparison rules; compose bounded certificates."""
import argparse,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import stem_proof_domains as p
import stem_proof_repair as repair
import stem_recurrent_extended as ext
import stem_recurrent_arithmetic as rec
from axiom_gtc.hybrid_quantum_transformer import Block
from axiom_gtc.sparse_causal_quantum_ffn import SparseCausalQuantumFFN

VOCAB=["PAD","EOS","cmp","and","or","implies","not","lt","eq","gt"]+[str(i) for i in range(10)]
IDX={t:i for i,t in enumerate(VOCAB)};L=6;B=32;CAP=300
def local():
    rows=[]
    for a,b in itertools.product(range(10),repeat=2):rows.append((("cmp",str(a),str(b)),"lt" if a<b else "gt" if a>b else "eq"))
    for op,a,b in itertools.product(("and","or","implies"),range(2),range(2)):
        rows.append(((op,str(a),str(b)),str(int(a and b if op=="and" else a or b if op=="or" else not a or b))))
    for a in range(2):rows.append((("not",str(a),"0"),str(int(not a))))
    return rows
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
    rows=local();x=torch.full((len(rows),L),IDX["PAD"],dtype=torch.long);y=torch.full_like(x,-100)
    for i,(prompt,answer) in enumerate(rows):
        seq=torch.tensor([IDX[t] for t in (*prompt,answer,"EOS")]);x[i,:len(seq)-1]=seq[:-1];y[i,2:4]=seq[3:]
    return x,y
@torch.no_grad()
def inferred(m):
    m.eval();rows=local();out={}
    for i in range(0,len(rows),B):
        r=rows[i:i+B];x=torch.full((len(r),L),IDX["PAD"],dtype=torch.long)
        x[:,:3]=torch.tensor([[IDX[t] for t in a] for a,b in r]);a=m(x)[:,2].argmax(-1);x[:,3]=a
        e=m(x)[:,3].argmax(-1)
        for (q,_),v,z in zip(r,a.tolist(),e.tolist()):out[q]=VOCAB[v] if VOCAB[z]=="EOS" else None
    return out

class Learned:
    def __init__(self,table):self.table=table
    def digit(self,a,b):return self.table.get(("cmp",str(a),str(b)))
    def eq(self,a,b):return self.digit(a,b)=="eq"
    def gate(self,o,a,b=0):
        v=self.table.get((o,str(int(a)),str(int(b))))
        if v not in ("0","1"):raise ValueError("unadmitted gate")
        return int(v)
    def greater(self,a,b):
        a,b=str(abs(a)),str(abs(b))
        if len(a)!=len(b):return len(a)>len(b)
        for x,y in zip(a,b):
            v=self.digit(x,y)
            if v=="gt":return True
            if v=="lt":return False
            if v!="eq":raise ValueError("unadmitted comparator")
        return False

def group(t,learn):
    n=len(t)
    for a,b,c in itertools.product(range(n),repeat=3):
        if not learn.eq(t[t[a][b]][c],t[a][t[b][c]]):return ["assoc_fail",p.v(a),p.v(b),p.v(c),p.EOS]
    ids=[e for e in range(n) if all(learn.eq(t[e][a],a) and learn.eq(t[a][e],a) for a in range(n))]
    if not ids:return ["no_id",p.EOS]
    e=ids[0]
    for a in range(n):
        if not any(learn.eq(t[a][b],e) and learn.eq(t[b][a],e) for b in range(n)):return ["inverse_fail",p.v(e),p.v(a),p.EOS]
    return ["group_yes",p.v(e),p.EOS]
def setop(a,b,op,learn):
    return sum(learn.gate(op,(a>>i)&1,(b>>i)&1)<<i for i in range(4))
def topology(f,learn):
    ss=set(f)
    if 0 not in ss:return ["missing_empty",p.EOS]
    if 15 not in ss:return ["missing_full",p.EOS]
    for a,b in itertools.product(sorted(ss),repeat=2):
        if setop(a,b,"or",learn) not in ss:return ["union_fail",p.v(a),p.v(b),p.EOS]
        if setop(a,b,"and",learn) not in ss:return ["intersect_fail",p.v(a),p.v(b),p.EOS]
    return ["topology_yes",p.EOS]
def logic(t,learn):
    outcomes=[]
    for bits in range(8):
        stack=[]
        for q in t:
            if q in ("x","y","z"):stack.append((bits>>(ord(q)-ord("x")))&1)
            elif q=="not":stack.append(learn.gate("not",stack.pop()))
            else:b,a=stack.pop(),stack.pop();stack.append(learn.gate(q,a,b))
        outcomes.append(stack[0])
    if all(outcomes):return ["tautology",p.EOS]
    if not any(outcomes):return ["contradiction",p.EOS]
    return ["contingent",p.v(outcomes.index(1)),p.v(outcomes.index(0)),p.EOS]
def norm(obj,learn):
    biggest=0
    for a in obj:
        if learn.greater(a,biggest):biggest=abs(a)
    return ["norm_bound",p.v(biggest),p.EOS]
def compose(row,learn):
    return {"algebra":group,"topology":topology,"logic":logic,"functional":norm}[row[2]](row[3],learn)

def fit(mode,seed,outdir):
    torch.manual_seed(seed);m=Model(mode);opt=torch.optim.AdamW(m.parameters(),lr=.004);x,y=tensors();rng=torch.Generator().manual_seed(seed+1)
    elapsed=0.;best=-1;state=None;history=[]
    for epoch in range(1,CAP+1):
        m.train()
        for ids in torch.randperm(len(x),generator=rng).split(B):
            start=time.perf_counter();opt.zero_grad(set_to_none=True);z=m(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(VOCAB)),y[ids].flatten(),ignore_index=-100);loss.backward();opt.step();elapsed+=time.perf_counter()-start
        if epoch%10==0:
            table=inferred(m);score=sum(table[q]==v for q,v in local());history.append({"epoch":epoch,"local_exact":score,"seconds":elapsed})
            if score>best:best=score;state={k:v.detach().clone() for k,v in m.state_dict().items()}
            if epoch%50==0 or score==len(local()):print("COMPOSE",mode,seed,epoch,score,flush=True)
            if score==len(local()):break
    m.load_state_dict(state);path=outdir/f"stem-proof-composition-{mode}-{seed}.npz";np.savez_compressed(path,**{k:v.numpy() for k,v in state.items()})
    return m,{"parameters":sum(x.numel() for x in m.parameters()),"history":history,"local_cases":len(local()),"local_exact":best,"training_seconds":elapsed,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

def analyze_bounds(mode,seed,rows):
    # Existing learned carry/product cells compute the conservative threshold N.
    carryseed=261229 if seed==261255 else 261230;prodseed=261231 if seed==261255 else 261232
    add=ext.load_model(mode,Path(f"benchmarks/data/stem-recurrent-checkpoints/stem-recurrent-{mode}-{carryseed}.npz"))
    prod=ext.load_model(mode,Path(f"benchmarks/data/stem-product-checkpoints/stem-product-{mode}-{prodseed}.npz"))
    obj=[r[3] for r in rows];n=ext.multiply(add,prod,[(str(c),str(q)) for f,c,d,eps,q in obj])
    if any(v is None for v in n):raise RuntimeError("learned multiplication abstained")
    quot=ext.divide(add,[(x,str(o[3])) for x,o in zip(n,obj)])
    if any(v is None for v in quot):raise RuntimeError("learned division abstained")
    ns=rec.recurrent(add,[(q[0],"1") for q in quot],"a")
    exact=0
    for o,x in zip(obj,ns):
        if x is None:continue
        f,c,d,eps,q=o;k=int(x)
        exact+=1<=k<=4096 and (eps*(k+d)>c*q if f=="reciprocal" else eps*(k+d)**2>c*q if f=="square" else eps*(1<<k)>c*q)
    return {"cases":len(rows),"verified":exact}

def panel(m,mode,seed,rows):
    learn=Learned(inferred(m));out={}
    for row in rows:
        if row[2]=="analysis":continue
        d=out.setdefault(row[2],{"cases":0,"verified":0,"canonical_exact":0});d["cases"]+=1
        try:q=compose(row,learn)
        except (ValueError,TypeError):continue
        d["verified"]+=p.verify(row,q);d["canonical_exact"]+=q==row[1]
    out["analysis"]=analyze_bounds(mode,seed,[r for r in rows if r[2]=="analysis"])
    # Out-of-range formula depths and integer magnitudes: no new local rule.
    examples=[("logic",("x","y","and","z","implies","x","not","or")),("functional",(123456789,-999999999,42,0))]
    out["larger_functional_bound"]=norm(examples[1][1],learn)[1]
    return out

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);a.add_argument("--checkpoint-dir",type=Path,required=True);v=a.parse_args()
    torch.set_num_threads(1);v.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    rows=p.dataset()["test"];out={"scope":"Learned complete decimal comparison and Boolean truth cells; bounded deterministic host composes finite group/topology/propositional certificates and max-norm bounds; exact independent checkers. Sequence thresholds computed with existing learned digit arithmetic. Local table is computed by trained model, not truth oracle. No unrestricted proof system or quantum advantage claim.","seeds":{}}
    for seed in (261255,261256):
        out["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            m,r=fit(mode,seed,v.checkpoint_dir);r["test"]=panel(m,mode,seed,rows)
            out["seeds"][str(seed)][mode]=r;v.out.write_text(json.dumps(out,indent=2)+"\n")
