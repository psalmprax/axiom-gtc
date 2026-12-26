"""Contract the actual learned RY/CNOT readout in the Heisenberg picture."""
import argparse,ctypes as C,functools,hashlib,json,math,platform,statistics
from pathlib import Path
import numpy as np
import torch
import stem_cost_ranker as c
import stem_theorem_search as t
import stem_theorem_profiles as old

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/"native/proof_rank/bin/linux-x86_64/libproof_rank.so"
LIB_SHA256="6eda9567d18a20f8607e984f31ccb8dab3a60be285624c777c8d64ee57423068"
def cx(x,z,q):
    # X^x Z^z canonical ordering with Hermitian Pauli phase i^popcount(x&z).
    before=(x&z).bit_count()
    if x&(1<<q):x^=1<<(q+1)
    if z&(1<<(q+1)):z^=1<<q
    delta=(before-(x&z).bit_count())%4
    if delta not in (0,2):raise ValueError("non-Hermitian conjugate")
    return x,z,1 if delta==0 else -1
def ent(x,z,layer):
    order=[q for p in range(2) for q in range((layer%2)^p,7,2)]
    sign=1
    for q in reversed(order):
        x,z,s=cx(x,z,q);sign*=s
    return x,z,sign
def polynomial(theta,head):
    """Compile linear observable into sparse product-state expectation terms."""
    out={}
    obs=[(0,1<<q) for q in range(8)]+[(0,3<<q) for q in range(7)]+[(1<<q,0) for q in range(8)]
    for (x,z),w in zip(obs,head):
        x,z,s=ent(x,z,1);terms=[(x,z,float(w)*s)]
        for q in range(8):
            b=1<<q;cs=math.cos(float(theta[8+q]));sn=math.sin(float(theta[8+q]));new=[]
            for x,z,w in terms:
                if bool(x&b)==bool(z&b):new.append((x,z,w))
                else:
                    new.append((x,z,w*cs))
                    new.append((x^b,z^b,w*(sn if x&b else -sn)))
            terms=new
        for x,z,w in terms:
            x,z,s=ent(x,z,0)
            if not x&z:out[x,z]=out.get((x,z),0)+w*s
    return sorted((x,z,v) for (x,z),v in out.items() if v!=0)
class NativeRanker:
    def __init__(self,m,mode):
        if mode not in ("hybrid","classical"):raise ValueError("unknown mode")
        if platform.system()!="Linux" or platform.machine()!="x86_64" or hashlib.sha256(LIB.read_bytes()).hexdigest()!=LIB_SHA256:raise RuntimeError("native artifact mismatch")
        self.mode=mode;self.w={k:np.ascontiguousarray(v.detach().numpy(),dtype=np.float32) for k,v in m.state_dict().items()}
        w=self.w;self.n=w["body.0.weight"].shape[1]
        shapes={"body.0.weight":(32,self.n),"body.0.bias":(32,),"body.2.weight":(8,32),"body.2.bias":(8,),"head.weight":(1,23 if mode=="hybrid" else 4),"head.bias":(1,)}
        if mode=="hybrid":shapes["quantum.theta"]=(16,)
        else:shapes.update({"quantum.0.weight":(4,8),"quantum.0.bias":(4,)})
        if set(w)!=set(shapes) or not all(w[k].shape==shape and np.isfinite(w[k]).all() for k,shape in shapes.items()):raise ValueError("invalid ranker weights")
        self.poly=polynomial(w["quantum.theta"].ravel(),w["head.weight"].ravel()) if mode=="hybrid" else []
        if mode=="hybrid" and not self.poly:raise ValueError("zero observable is not supported")
        self.mx=np.array([v[0] for v in self.poly],dtype=np.uint16);self.mz=np.array([v[1] for v in self.poly],dtype=np.uint16);self.coef=np.array([v[2] for v in self.poly],dtype=np.float64)
        self.lib=C.CDLL(str(LIB));self.lib.proof_rank_abi.restype=C.c_uint
        if self.lib.proof_rank_abi()!=1:raise RuntimeError("ABI mismatch")
        P=C.c_void_p
        self.fn=self.lib.proof_rank_forward
        self.fn.argtypes=[C.c_size_t,C.c_int]+[P]*9+[C.c_size_t]+[P]*3+[C.c_float,P];self.fn.restype=C.c_int
    def __call__(self,x):
        x=np.ascontiguousarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=self.n or not 1<=len(x)<=4096 or not np.isfinite(x).all():raise ValueError("invalid input")
        w=self.w;o=np.empty(len(x),dtype=np.float32)
        ptr=lambda a:a.ctypes.data if a is not None else None
        a=[x,w["body.0.weight"],w["body.0.bias"],w["body.2.weight"],w["body.2.bias"],w.get("quantum.theta"),self.mx,self.mz,self.coef]
        b=[w.get("quantum.0.weight"),w.get("quantum.0.bias"),w["head.weight"]]
        if self.fn(len(x),self.n,*map(ptr,a),len(self.poly),*map(ptr,b),float(w["head.bias"][0]),ptr(o)):raise RuntimeError("native error")
        return o

def scorer(eval_fn,skip=True):
    cache={};stats={"calls":0,"scores":0,"skips":0}
    def rank(ctx,g,aa):
        if len(aa)<2:return aa
        aa=sorted(aa,key=c.tier)
        if skip and c.tier(aa[0])==0:
            stats["skips"]+=1;return aa # any exact/False proof is immediately accepted
        key=(ctx,g,tuple(aa))
        if key not in cache:
            groups={}
            for a in aa:groups.setdefault(c.tier(a),[]).append(a)
            need=[a for group in groups.values() if len(group)>1 for a in group] if skip else aa
            if need:
                s=eval_fn([c.features(ctx,g,a) for a in need]);stats["calls"]+=1;stats["scores"]+=len(need)
                scores=dict(zip(need,s));cache[key]=sorted(aa,key=lambda a:(c.tier(a),-scores.get(a,0.)))
            else:stats["skips"]+=1;cache[key]=aa
        return cache[key]
    return rank,stats

def timed(rows,make,proofs=None):
    results=[]
    for i in range(3):
        rank,stats=make()
        result=c.panel(rows,rank,128,proofs if i==0 else None)
        result.update(stats);results.append(result)
    return {"runs":results,"median_seconds":statistics.median(v["seconds"] for v in results)}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parts=t.dataset();first=c.fresh(parts);second=c.fresh(parts,261266,first);strict=c.fresh(parts,261268,first+second,True)
    result={"scope":"No retraining; strict previously frozen alpha-disjoint panel; native sparse Heisenberg readout vs original Torch and matched optimized classical backend. Three cold timed runs; same node budget, explicit proof terms. No quantum hardware claim.","seeds":{}}
    proofs={};originals={k:getattr(c,k) for k in ("closure","size","depth","atoms","facts")}
    def reset():
        for k,v in originals.items():setattr(c,k,v)
    def memo():
        for k,v in originals.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
    result["structural"]=timed(strict,lambda:(old.heuristic,{}))
    for seed in (261264,261265):
        result["seeds"][str(seed)]={}
        for mode in ("hybrid","classical"):
            path=ROOT/f"benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{mode}-{seed}.npz"
            with np.load(path) as arrays:
                m=c.Model(mode,arrays["body.0.weight"].shape[1]);m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
            m.eval();n=NativeRanker(m,mode)
            @torch.no_grad()
            def torch_eval(x):return m(torch.tensor(x,dtype=torch.float32)).numpy()
            rng=np.random.default_rng(seed);v=rng.uniform(-1,1,(1024,n.n)).astype(np.float32)
            err=float(np.max(np.abs(n(v)-torch_eval(v))))
            assert err<1e-4,(mode,err)
            runs={"random_score_max_abs_error":err,"polynomial_terms":len(n.poly),"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
            for name in ("torch_original","torch_memo_skip","native_memo_skip"):
                key=f"{mode}-{seed}-{name}";proofs[key]={"heldout":[]}
                out=[]
                for i in range(3):
                    reset()
                    if name=="torch_original":rank,cache=c.scorer(m,True);stats={}
                    else:
                        memo();rank,stats=scorer(n if name.startswith("native") else torch_eval)
                    rr=c.panel(strict,rank,128,proofs[key]["heldout"] if i==0 else None);rr.update(stats);out.append(rr)
                reset();runs[name]={"runs":out,"median_seconds":statistics.median(v["seconds"] for v in out)}
            # Negative controls independent from timing.
            memo();rank,_=scorer(n);runs["negative"]=c.panel(parts["negative"],rank,128);reset()
            assert runs["negative"]["proved"]==0
            result["seeds"][str(seed)][mode]=runs
            print(mode,seed,err,len(n.poly),[(k,v["runs"][0]["proved"],v["runs"][0]["nodes"],v["median_seconds"]) for k,v in runs.items() if isinstance(v,dict) and "runs" in v],flush=True)
    result["lean_theorems_exported"]=t.export_lean(proofs,a.lean_out)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
