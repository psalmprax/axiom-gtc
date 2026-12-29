"""Non-planted structurally connected shallow quantum circuit benchmark."""
import argparse,json,os,random,subprocess,sys,time
from pathlib import Path
from axiom_gtc.continuous_heisenberg import compile_continuous,expectation,certified_trig
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.r37_external_factored import (prepare_factored_affine,expectation_query_factored,certified_query_slice)
from benchmark_r37_external import _aer_child,ANGLES,_word

def fixture(seed):
    n=(12,16,24,32,40,48,56,60)[seed-37100];rng=random.Random(seed)
    ops=[("RY",j,rng.choice(ANGLES)) for j in range(n)]
    # Connected path edge coverage; irregular angles, local Pauli axes, CX
    # directions and additional Clifford phase. No disjoint latent chart.
    for layer in range(3):
        for j in range(layer%2,n-1,2):
            a,b=(j,j+1) if rng.getrandbits(1) else (j+1,j)
            ops.append(("CX",a,b))
        for j in range(n):
            op=rng.choice(("RX","RY","RZ"));ops.append((op,j,rng.choice(ANGLES)))
            if rng.randrange(3)==0:ops.append((rng.choice(("H","S")),j))
    obs=[]
    for j in range(12):
        start=rng.randrange(n);sites=tuple(range(start,min(n,start+1+j%3)))
        obs.append(_word(rng,sites))
    return dict(seed=seed,n=n,ops=ops,obs=obs,family="connected-native-path")

def child(seed,route):
    f=fixture(seed);n=f["n"]
    if route.startswith("aer"):return _aer_child(f,route)
    certified_trig.cache_clear();t=time.perf_counter();p=compile_continuous(n,f["ops"]);ct=time.perf_counter()-t
    if route=="query-factor":
        rows=[expectation_query_factored(p,*q) for q in f["obs"]]
        extra=dict(max_slots=max(r["declared_slots"] for r in rows),max_rank=max((r["rank"] or 0) for r in rows),removed=sum(r["skipped"] for r in rows))
    elif route=="query-affine":
        rows=[];slots=[]
        for q in f["obs"]:
            sp,stats=certified_query_slice(p,*q);s=prepare_affine(sp,max_coefficients=1<<20,max_work=100_000_000,sparse_fallback=False)
            rows.append(s.expectation(*q));slots.append(s.peak_coefficients)
        extra=dict(max_slots=max(slots))
    elif route=="global-factor":
        s=prepare_factored_affine(p);rows=[s.expectation(*q) for q in f["obs"]]
        extra=dict(max_slots=s.plan.slots if s.plan else 0)
    elif route=="heisenberg":
        rows=[expectation(p,*q,max_terms=4096,tolerance=1e-8,max_work=5_000_000) for q in f["obs"]]
        extra=dict(max_slots=max(r["peak_retained"] for r in rows))
    else:raise ValueError("route")
    return dict(status="ok" if all(r["admitted"] for r in rows) else "refused",admitted=sum(r["admitted"] for r in rows),
                seconds=time.perf_counter()-t,compile_seconds=ct,values=[r["estimate"] for r in rows],intervals=[[r["lower"],r["upper"]] for r in rows],**extra)

def main(path):
    rows=[]
    for seed in range(37100,37108):
        f=fixture(seed);routes={}
        todo=["query-factor","query-affine","global-factor","heisenberg","aer-mps"]
        if f["n"]<=16:todo.append("aer-dense")
        for route in todo:
            try:
                r=subprocess.run([sys.executable,__file__,"--child",str(seed),route],capture_output=True,text=True,timeout=12,
                                  env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
                item=json.loads(r.stdout) if r.returncode==0 else dict(status="failure",error=r.stderr[-200:].replace(str(Path.cwd()),"[checkout]"))
            except subprocess.TimeoutExpired:item=dict(status="timeout",cap_seconds=12)
            routes[route]=item;print(seed,f["n"],route,item["status"],item.get("seconds"),flush=True)
        reference=next((routes[k] for k in ("aer-dense","aer-mps") if routes.get(k,{}).get("status")=="ok"),None)
        if reference:
            for k,r in routes.items():
                if r["status"]=="ok":
                    e=max(abs(a-b) for a,b in zip(r["values"],reference["values"]));r["max_error"]=e;assert e<1e-8,(seed,k,e)
                    if "intervals" in r:
                        r["external_enclosed_with_1e-8"]=all(l-1e-8<=x<=h+1e-8 for (l,h),x in zip(r["intervals"],reference["values"]))
        rows.append(dict(seed=seed,n=f["n"],native_ops=len(f["ops"]),routes=routes));path.write_text(json.dumps(dict(rows=rows),indent=2)+"\n")
if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path);q.add_argument("--child",nargs=2);a=q.parse_args()
    if a.child:
        seed,route=a.child
        try:print(json.dumps(child(int(seed),route)))
        except Exception as e:print(json.dumps(dict(status="failure",error=type(e).__name__+": "+str(e)[:200])))
    else:main(a.out)
