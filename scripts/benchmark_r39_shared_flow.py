"""Frozen R38 and preregistered R39 connected-graph shared-flow panel."""
import argparse,concurrent.futures,json,os,random,subprocess,sys,time
from pathlib import Path
from axiom_gtc.continuous_heisenberg import certified_trig
from axiom_gtc.r38_pauli_flow_refined import observables_flow
from axiom_gtc.r39_shared_flow import observables_shared_flow
from axiom_gtc.r39_shared_portfolio import observables_shared_portfolio
from benchmark_r38_pauli_flow import fixture as old_fixture,reorder
from benchmark_r37_external import _aer_child,ANGLES,_word

WIDTHS=(12,16,24,32,16,20,24,32,48,64,96,128)
def fixture(seed):
    if seed<39000:return old_fixture(seed)
    i=(seed-39000)%100;n=WIDTHS[i];rng=random.Random(seed)
    ops=[("RY",j,rng.choice(ANGLES)) for j in range(n)]
    if i<6:
        edges=[(j,(j+1)%n) for j in range(n)]
        if i<4:edges.extend((j,j+n//2) for j in range(0,n//2,2))
        else:edges.extend(tuple(rng.sample(range(n),2)) for _ in range(2*n))
        for layer in range(2+i%2):
            order=edges[:];rng.shuffle(order)
            for a,b in order:
                if rng.getrandbits(1):a,b=b,a
                ops.append((rng.choice(("CX","CZ")),a,b))
            for q in range(n):
                ops.append((rng.choice(("RX","RY","RZ")),q,rng.choice(ANGLES)))
                if rng.randrange(3)==0:ops.append((rng.choice(("H","S","SDG")),q))
        obs=[]
        for j in range(3):
            x=z=0
            for q in range(n):
                a,b=rng.choice(((1,0),(0,1),(1,1)));x|=a<<q;z|=b<<q
            obs.append((x,z))
        anchors=rng.sample(range(n),3)
        for q in anchors:
            sites=tuple((q+j)%n for j in range(4))
            for k in range(4):
                while True:
                    o=_word(rng,sites)
                    if o not in obs:obs.append(o);break
        family="non-tree" if i<4 else "dense"
    else:
        edges=[(j,j+1) for j in range(n-1)]
        if i%2:edges.extend((j,j+2) for j in range(1,n-2,5))
        for layer in range(3+i%2):
            for a,b in edges:
                if a%2!=layer%2 and b-a==1:continue
                if rng.getrandbits(1):a,b=b,a
                ops.append((rng.choice(("CX","CZ")),a,b))
            for q in range(n):
                ops.append((rng.choice(("RX","RY","RZ")),q,rng.choice(ANGLES)))
                if rng.randrange(4)==0:ops.append((rng.choice(("H","S","SDG")),q))
        obs=[];target=24 if n<64 else 48
        anchors=rng.sample(range(3,n-3),target//6)
        for q in anchors:
            sites=tuple(range(q-2,q+3))
            for k in range(6):
                while True:
                    o=_word(rng,sites)
                    if o not in obs:obs.append(o);break
        family="wide-local"
    return dict(seed=seed,n=n,ops=ops,obs=obs,family=family,edges=edges)

def child(seed,route):
    f=fixture(seed);n=f["n"]
    if route.startswith("aer"):
        if route=="aer-mps-dfs":return _aer_child(reorder(f),"aer-mps")
        return _aer_child(f,route)
    if route=="gate":
        from benchmark_r38_gate_tensor_reference import one
        start=time.perf_counter();rows=[]
        for obs in f["obs"]:
            try:
                v,peak,work,gates=one(n,f["ops"],obs)
                rows.append(dict(status="ok",value=v,peak=peak,work=work,retained_gates=gates))
            except (MemoryError,ValueError) as exc:rows.append(dict(status="refused",reason=str(exc)))
        return dict(status="ok" if all(r["status"]=="ok" for r in rows) else "refused",
            admitted=sum(r["status"]=="ok" for r in rows),seconds=time.perf_counter()-start,
            values=[r.get("value") for r in rows],max_table=max((r.get("peak",0) for r in rows),default=0))
    certified_trig.cache_clear();start=time.perf_counter()
    if route=="r38":
        r=observables_flow(n,f["ops"],f["obs"])
        extra=dict(peak_live_entries=max((v.get("peak_live_entries",0) for v in r["results"]),default=0),
                   peak_table_entries=max((v.get("peak_table_entries",0) for v in r["results"]),default=0),
                   estimated_ring_products=sum(v.get("estimated_ring_products",0) for v in r["results"]))
    else:
        engine=observables_shared_flow if route=="r39" else observables_shared_portfolio
        r=engine(n,f["ops"],f["obs"])
        extra={k:r[k] for k in ("peak_live_entries","peak_table_entries","estimated_ring_products","shared_queries","fallback_queries","deduplicated","groups","attempts")}
    rows=r["results"]
    return dict(status="ok" if r["admitted"] else "refused",admitted=sum(v["admitted"] for v in rows),
                seconds=time.perf_counter()-start,values=[v.get("estimate") if v["admitted"] else None for v in rows],
                intervals=[[v["lower"],v["upper"]] if v["admitted"] else None for v in rows],**extra)

def run(seed,route,cap=35):
    try:
        r=subprocess.run([sys.executable,__file__,"--child",str(seed),route],capture_output=True,text=True,timeout=cap,
            env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        v=json.loads(r.stdout) if r.returncode==0 else dict(status="failure",error=r.stderr[-300:].replace(str(Path.cwd()),"[checkout]"))
    except subprocess.TimeoutExpired:v=dict(status="timeout",cap_seconds=cap)
    except Exception as exc:v=dict(status="failure",error=str(exc))
    return seed,route,v

def reference_holdout(path):
    out={}
    cases=[(s,"aer-dense") if fixture(s)["n"]<=20 else (s,"aer-mps-dfs") for s in range(39100,39106)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(run,s,k,15) for s,k in cases]):
            s,k,v=fut.result();out.setdefault(s,{})[k]=v
            print(s,k,v["status"],v.get("seconds"),flush=True)
            path.write_text(json.dumps(dict(rows=[dict(seed=s,routes=v) for s,v in sorted(out.items())]),indent=2)+"\n")

def main(path,panel,local_only,refined_only):
    seeds=(list(range(38000,38012))+list(range(38100,38106))+list(range(38200,38206))) if panel=="frozen" else list(range(39000,39012)) if panel=="new" else list(range(39100,39106))
    cases=[]
    for seed in seeds:
        f=fixture(seed)
        routes=["r39b"] if refined_only else ["r38","r39","r39b"]
        if panel!="frozen" and not local_only and not refined_only:routes+=["gate"]+(["aer-mps","aer-mps-dfs"] if f["n"]<=63 else [])+(["aer-dense"] if f["n"]<=20 else [])
        cases.extend((seed,r) for r in routes)
    rows={s:dict(seed=s,n=fixture(s)["n"],family=fixture(s)["family"],queries=len(fixture(s)["obs"]),native_ops=len(fixture(s)["ops"]),routes={}) for s in seeds}
    def save():path.write_text(json.dumps(dict(panel=panel,rows=list(rows.values())),indent=2)+"\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(run,*c) for c in cases]
        for fut in concurrent.futures.as_completed(futures):
            seed,route,r=fut.result();rows[seed]["routes"][route]=r
            print(seed,route,r["status"],r.get("admitted"),r.get("seconds"),flush=True);save()
    for item in rows.values():
        routes=item["routes"]
        for name in ("r38","r39","r39b"):
            if name not in routes:continue
            r=routes[name];max_err=0.;comparisons=0
            for k,b in routes.items():
                if k==name or "values" not in b:continue
                for a,y,v in zip(r.get("values",()),b["values"],r.get("intervals",())):
                    if a is None or y is None:continue
                    comparisons+=1;max_err=max(max_err,abs(a-y));assert abs(a-y)<1e-8,(item["seed"],name,k,a,y)
                    assert v[0]-1e-8<=y<=v[1]+1e-8
            r["comparisons"]=comparisons;r["max_error"]=max_err
    save()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--panel",choices=("frozen","new","holdout"),default="frozen")
    p.add_argument("--local-only",action="store_true");p.add_argument("--refined-only",action="store_true");p.add_argument("--holdout-reference-only",action="store_true");p.add_argument("--child",nargs=2);a=p.parse_args()
    if a.child:
        seed,route=a.child
        try:print(json.dumps(child(int(seed),route)))
        except Exception as exc:print(json.dumps(dict(status="failure",error=f"{type(exc).__name__}: {exc}")))
    elif a.holdout_reference_only:reference_holdout(a.out)
    else:main(a.out,a.panel,a.local_only,a.refined_only)
