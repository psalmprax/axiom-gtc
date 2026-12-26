"""Neural decimal multiplication cells and learned-arithmetic composition.

Truth is used in training and evaluation, never in the composition routines.
Host control performs decimal alignment, comparisons, iteration and parsing.
"""
import argparse,hashlib,json,random,time
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import stem_recurrent_arithmetic as rec
import stem_quantum_transformer as old
from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer

L=7
B=32
CAP=500

def prompt(a,b):return f"f:{a}{b}="
def product_truth(a,b):return (a*b%10,a*b//10)
def cells():return [(a,b) for a in range(10) for b in range(10)]
def tensors():
    rows=cells();x=torch.zeros((len(rows),L),dtype=torch.long);y=torch.full_like(x,-100)
    for i,(a,b) in enumerate(rows):
        lo,hi=product_truth(a,b);seq=[old.IDX[t] for t in prompt(a,b)+f"{lo}{hi}!"]
        x[i]=torch.tensor(seq[:-1]);y[i,4:]=torch.tensor(seq[5:])
    return x,y

@torch.no_grad()
def product_predict(m,requests):
    m.eval();out=[]
    for lo in range(0,len(requests),64):
        r=requests[lo:lo+64];x=torch.zeros((len(r),L),dtype=torch.long)
        x[:,:5]=torch.tensor([[old.IDX[t] for t in prompt(*q)] for q in r])
        d=m(x)[:,4].argmax(-1);x[:,5]=d
        c=m(x)[:,5].argmax(-1);x[:,6]=c
        end=m(x)[:,6].argmax(-1)
        for i,j,k in zip(d.tolist(),c.tolist(),end.tolist()):
            a,b=old.VOCAB[i],old.VOCAB[j]
            out.append((int(a),int(b)) if a.isdigit() and b.isdigit() and k==old.EOS else None)
    return out

def strip(s):return s.lstrip("0") or "0"
def canonical(s):return type(s) is str and 1<=len(s)<=256 and s.isascii() and s.isdigit() and (s=="0" or s[0]!="0")
def valid_pairs(pairs):
    if not 1<=len(pairs)<=128 or any(len(p)!=2 or not all(canonical(v) for v in p) for p in pairs):raise ValueError("bounded canonical unsigned decimal pairs required")
def ge(a,b):return (len(a),a)>=(len(b),b)

def multiply(add,prod,pairs):
    valid_pairs(pairs);n=max(len(a) for a,b in pairs);m=max(len(b) for a,b in pairs)
    if n+m>256:raise ValueError("product digit capacity")
    # Row states for each multiplier digit. No numerical product in host.
    rows=[]
    for k,(a,b) in enumerate(pairs):
        for j,d in enumerate(b[::-1]):
            rows.append([k,j,a[::-1].ljust(n,"0"),int(d),0,[],False])
    for i in range(n):
        live=[j for j,s in enumerate(rows) if not s[6]]
        products=product_predict(prod,[(int(rows[j][2][i]),rows[j][3]) for j in live])
        req=[];kept=[]
        for j,p in zip(live,products):
            if p is None:rows[j][6]=True;continue
            kept.append((j,p[1]));req.append(("a",p[0],rows[j][4],0))
        sums=rec.predict(add,req);req=[];next_kept=[]
        for (j,h),s in zip(kept,sums):
            if s is None:rows[j][6]=True;continue
            rows[j][5].append(str(s[0]));next_kept.append(j);req.append(("a",h,s[1],0))
        for j,s in zip(next_kept,rec.predict(add,req)):
            if s is None or s[1]:rows[j][6]=True
            else:rows[j][4]=s[0]
    by_pair=[{} for _ in pairs];bad=[False]*len(pairs)
    for k,j,a,b,c,d,failed in rows:
        if failed:bad[k]=True
        else:by_pair[k][j]=strip(str(c)+"".join(reversed(d))+"0"*j)
    total=["0"]*len(pairs)
    for j in range(m):
        live=[k for k in range(len(pairs)) if not bad[k] and j in by_pair[k]]
        if not live:continue
        for k,r in zip(live,rec.recurrent(add,[(total[k],by_pair[k][j]) for k in live],"a")):
            if r is None:bad[k]=True
            else:total[k]=r
    return [None if bad[k] else v for k,v in enumerate(total)]

def divide(add,pairs):
    valid_pairs(pairs);n=max(len(a) for a,b in pairs)
    rem=["0"]*len(pairs);quot=[[] for _ in pairs];bad=[b=="0" for a,b in pairs]
    digits=[a.rjust(n,"0") for a,b in pairs]
    for i in range(n):
        count=[0]*len(pairs)
        for k in range(len(pairs)):
            if not bad[k]:rem[k]=strip(rem[k]+digits[k][i])
        for _ in range(10):
            live=[k for k,(_,b) in enumerate(pairs) if not bad[k] and ge(rem[k],b)]
            if not live:break
            for k,v in zip(live,rec.recurrent(add,[(rem[k],pairs[k][1]) for k in live],"m")):
                if v is None or not canonical(v) or ge(v,rem[k]) or count[k]==9:bad[k]=True
                else:rem[k]=v;count[k]+=1
        for k in range(len(pairs)):
            if not bad[k]:
                if ge(rem[k],pairs[k][1]):bad[k]=True
                else:quot[k].append(str(count[k]))
    return [None if bad[k] else (strip("".join(quot[k])),rem[k]) for k in range(len(pairs))]

def normalize(add,pairs):
    valid_pairs(pairs);a=[x for x,y in pairs];b=[y for x,y in pairs];bad=[v=="0" for v in b]
    for _ in range(1024):
        live=[k for k in range(len(pairs)) if not bad[k] and b[k]!="0"]
        if not live:break
        for k,d in zip(live,divide(add,[(a[k],b[k]) for k in live])):
            if d is None:bad[k]=True
            else:a[k],b[k]=b[k],d[1]
    live=[k for k in range(len(pairs)) if not bad[k] and b[k]=="0" and a[k]!="0"]
    result=[None]*len(pairs)
    if live:
        nums=divide(add,[(pairs[k][0],a[k]) for k in live])
        dens=divide(add,[(pairs[k][1],a[k]) for k in live])
        for k,x,y in zip(live,nums,dens):
            if x is not None and y is not None and x[1]==y[1]=="0" and y[0]!="0":result[k]=(x[0],y[0])
    return result

def fractions(add,prod,rows,op):
    if op not in ("+","*") or not 1<=len(rows)<=32 or any(len(v)!=4 or not all(canonical(x) for x in v) for v in rows):raise ValueError("bounded unsigned fraction operations")
    live=[i for i,(a,b,c,d) in enumerate(rows) if b!="0" and d!="0"]
    result=[None]*len(rows)
    if not live:return result
    den=multiply(add,prod,[(rows[k][1],rows[k][3]) for k in live])
    if op=="*":num=multiply(add,prod,[(rows[k][0],rows[k][2]) for k in live])
    else:
        left=multiply(add,prod,[(rows[k][0],rows[k][3]) for k in live]);right=multiply(add,prod,[(rows[k][2],rows[k][1]) for k in live])
        num=[None]*len(live);ok=[j for j,(a,b) in enumerate(zip(left,right)) if a is not None and b is not None]
        if ok:
            for j,v in zip(ok,rec.recurrent(add,[(left[j],right[j]) for j in ok],"a")):num[j]=v
    ok=[j for j,(a,b) in enumerate(zip(num,den)) if a is not None and b is not None]
    if ok:
        for j,v in zip(ok,normalize(add,[(num[j],den[j]) for j in ok])):result[live[j]]=v
    return result

def expression(add,prod,rows,kind):
    # Fixed explicitly supplied expression skeletons, no natural-language parser.
    if kind not in ("integer","rational"):raise ValueError("unknown skeleton")
    products=multiply(add,prod,[(a,b) for a,b,c,d,e in rows])
    ok=[i for i,p in enumerate(products) if p is not None];result=[None]*len(rows)
    if not ok:return result
    nums=rec.recurrent(add,[(products[i],rows[i][2]) for i in ok],"a")
    dens=rec.recurrent(add,[(rows[i][3],rows[i][4]) for i in ok],"a")
    keep=[j for j,(n,d) in enumerate(zip(nums,dens)) if n is not None and d is not None]
    if not keep:return result
    fn=divide if kind=="integer" else normalize
    for j,v in zip(keep,fn(add,[(nums[j],dens[j]) for j in keep])):result[ok[j]]=v
    return result

def score(got,truth):
    return {"exact":sum(a==b for a,b in zip(got,truth)),"examples":len(truth),"abstained":sum(a is None for a in got)}

def panel(add,prod):
    rng=random.Random(261231);report={}
    for width in (3,6,12,24):
        p=[(str(rng.randrange(10**(width-1),10**width)),str(rng.randrange(10**(width-1),10**width))) for _ in range(12)]
        p += [("9"*width,"9"*width),("0","9"*width),("1","9"*width),("9"*width,"1")]
        report[f"multiply_{width}"]=score(multiply(add,prod,p),[str(int(a)*int(b)) for a,b in p])
        p=[(str(rng.randrange(10**(width-1),10**width)),str(rng.randrange(1,10**max(1,width//2)))) for _ in range(12)]
        p += [("9"*width,"9"),("0","7"),("1","9"*width),("9"*width,"1")]
        report[f"divide_{width}"]=score(divide(add,p),[(str(int(a)//int(b)),str(int(a)%int(b))) for a,b in p])
    rows=[tuple(str(rng.randrange(1,1000)) for _ in range(4)) for i in range(16)] + [("0","3","0","9"),("12","18","9","27")]
    for op in ("+","*"):
        truth=[]
        for a,b,c,d in rows:
            v=Fraction(int(a),int(b))+Fraction(int(c),int(d)) if op=="+" else Fraction(int(a),int(b))*Fraction(int(c),int(d))
            truth.append((str(v.numerator),str(v.denominator)))
        report["fraction_"+op]=score(fractions(add,prod,rows,op),truth)
    rows=[tuple(str(rng.randrange(1,1000)) for _ in range(5)) for i in range(20)]
    for kind in ("integer","rational"):
        truth=[]
        for a,b,c,d,e in rows:
            n=int(a)*int(b)+int(c);den=int(d)+int(e)
            if kind=="integer":truth.append((str(n//den),str(n%den)))
            else:
                v=Fraction(n,den);truth.append((str(v.numerator),str(v.denominator)))
        report["expression_"+kind]=score(expression(add,prod,rows,kind),truth)
    report["zero_divisor_rejected"]=divide(add,[("99","0")])==[None]
    return report

def load_model(mode,path):
    m=sparse_quantum_transformer(mode)
    with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
    return m.eval()

def fit(mode,seed,outdir):
    torch.manual_seed(seed);m=sparse_quantum_transformer(mode);opt=torch.optim.AdamW(m.parameters(),lr=.004)
    x,y=tensors();rng=torch.Generator().manual_seed(seed+1)
    elapsed=0.;best=-1;beststate=None;history=[];steps=0
    for epoch in range(1,CAP+1):
        m.train()
        for ids in torch.randperm(len(x),generator=rng).split(B):
            start=time.perf_counter();opt.zero_grad(set_to_none=True)
            z=m(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(old.VOCAB)),y[ids].flatten(),ignore_index=-100)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            elapsed+=time.perf_counter()-start;steps+=1
        if epoch%10==0 or epoch==CAP:
            exact=sum(x==product_truth(*q) for x,q in zip(product_predict(m,cells()),cells()))
            history.append({"epoch":epoch,"steps":steps,"local_exact":exact,"seconds":elapsed})
            if exact>best:best=exact;beststate={k:v.detach().clone() for k,v in m.state_dict().items()}
            if epoch%50==0 or exact==100:print(mode,seed,epoch,exact,round(elapsed,2),flush=True)
            if exact==100:break
    m.load_state_dict(beststate);path=outdir/f"stem-product-{mode}-{seed}.npz"
    np.savez_compressed(path,**{k:v.numpy() for k,v in beststate.items()})
    return m,{"parameters":sum(p.numel() for p in m.parameters()),"history":history,"best_local_exact":best,"training_seconds":elapsed,"steps":steps,"checkpoint":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);a.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    results={"scope":"Learned all 100 digit products, reuses independently trained 400 carry/borrow cells. Host grade-school multiplication, long division by learned subtraction, Euclidean gcd, fraction reduction, fixed multi-operation expression skeletons. No built-in integer arithmetic on result values during composition; independent Python integer and Fraction oracles only for training/evaluation. Pure algorithmic control is shared; not end-to-end STEM or quantum advantage.","seeds":{}}
    for seed,addseed in ((261231,261229),(261232,261230)):
        results["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            prod,result=fit(mode,seed,a.checkpoint_dir)
            addpath=Path(f"benchmarks/data/stem-recurrent-checkpoints/stem-recurrent-{mode}-{addseed}.npz")
            add=load_model(mode,addpath);result["carry_checkpoint"]=str(addpath);result["carry_sha256"]=hashlib.sha256(addpath.read_bytes()).hexdigest()
            result["composed"]=panel(add,prod)
            print("COMPOSED",mode,seed,result["composed"],flush=True)
            results["seeds"][str(seed)][mode]=result;a.out.write_text(json.dumps(results,indent=2)+"\n")
