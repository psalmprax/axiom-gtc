"""Frozen R38 graph panel; all routes evaluate the same Pauli expectations."""
import argparse, concurrent.futures, json, os, random, subprocess, sys, time
from pathlib import Path
from axiom_gtc.r38_pauli_flow import expectation_flow
from axiom_gtc.continuous_heisenberg import compile_continuous, certified_trig
from axiom_gtc.r37_bidirectional import unified_expectations
from benchmark_r37_external import _aer_child, ANGLES, _word

WIDTHS=(12,16,20,32,48,64,12,16,24,32,16,20)
def fixture(seed):
    i=(seed-38000)%100
    n=WIDTHS[i];rng=random.Random(seed)
    if i<6:
        edges=[(j,rng.randrange(max(1,j//3),j)) if j>1 and j//3>0 else (j,rng.randrange(j)) for j in range(1,n)]
        family="tree"
    elif i<10:
        edges=[(j,(j+1)%n) for j in range(n)]+[(j,j+n//2) for j in range(0,n//2,2)]
        family="ring-ladder"
    else:
        edges=[(j,(j+1)%n) for j in range(n)]+[tuple(rng.sample(range(n),2)) for _ in range(2*n)]
        family="dense-connected"
    relabel=list(range(n));rng.shuffle(relabel)
    edges=[(relabel[a],relabel[b]) for a,b in edges]
    ops=[("RY",j,rng.choice(ANGLES)) for j in range(n)]
    for layer in range(2+i%2):
        order=edges[:];rng.shuffle(order)
        for a,b in order:
            if rng.getrandbits(1):a,b=b,a
            ops.append((rng.choice(("CX","CZ")),a,b))
        for q in range(n):
            op=rng.choice(("RX","RY","RZ"));ops.append((op,q,rng.choice(ANGLES)))
            if rng.randrange(3)==0:ops.append((rng.choice(("H","S","SDG")),q))
    obs=[]
    for j in range(3):
        x=z=0
        for q in range(n):
            a,b=rng.choice(((1,0),(0,1),(1,1)));x|=a<<q;z|=b<<q
        obs.append((x,z))
    for j in range(3):obs.append(_word(rng,tuple(rng.sample(range(n),j+1))))
    return dict(seed=seed,n=n,ops=ops,obs=obs,family=family,edges=edges)

def reorder(f):
    n=f["n"];adj=[set() for _ in range(n)]
    for a,b in f["edges"]:adj[a].add(b);adj[b].add(a)
    # Graph-aware minimum-degree DFS; derived from ordinary circuit graph,
    # no planted ordering; deterministic ties by physical wire index.
    order=[];seen=set()
    def dfs(v):
        if v in seen:return
        seen.add(v);order.append(v)
        for w in sorted(adj[v],key=lambda q:(len(adj[q]),q)):dfs(w)
    for v in sorted(range(n),key=lambda q:(len(adj[q]),q)):dfs(v)
    perm={old:new for new,old in enumerate(order)}
    def mask(x):return sum(1<<perm[j] for j in range(n) if x>>j&1)
    ops=[]
    for op,*w in f["ops"]:
        if op in ("RX","RY","RZ"):ops.append((op,perm[w[0]],w[1]))
        else:ops.append((op,*(perm[j] for j in w)))
    return {**f,"ops":ops,"obs":[(mask(x),mask(z)) for x,z in f["obs"]]}

def child(seed,route):
    f=fixture(seed);n=f["n"]
    if route.startswith("aer"):
        if route=="aer-mps-dfs":return _aer_child(reorder(f),"aer-mps")
        return _aer_child(f,route)
    certified_trig.cache_clear();start=time.perf_counter()
    if route in ("flow","refined","portfolio"):
        from axiom_gtc.r38_pauli_flow_refined import expectation_flow_refined,expectation_flow_portfolio
        engine={"flow":expectation_flow,"refined":expectation_flow_refined,"portfolio":expectation_flow_portfolio}[route]
        rows=[engine(n,f["ops"],obs) for obs in f["obs"]]
        extra=dict(rows=rows,max_live=max(r.get("peak_live_entries",0) for r in rows),
                   max_table=max(r.get("peak_table_entries",0) for r in rows))
    else:
        p=compile_continuous(n,f["ops"]);r=unified_expectations(p,tuple(f["obs"]))
        rows=r.get("results",[]);extra=dict(selected_route=r.get("selected_route"),attempts=r.get("attempts"))
    return dict(status="ok" if len(rows)==len(f["obs"]) and all(r["admitted"] for r in rows) else "refused",
                admitted=sum(r["admitted"] for r in rows),seconds=time.perf_counter()-start,
                values=[r.get("estimate") if r["admitted"] else None for r in rows],
                intervals=[[r["lower"],r["upper"]] if r["admitted"] else None for r in rows],**extra)

def run(seed,route):
    try:
        r=subprocess.run([sys.executable,__file__,"--child",str(seed),route],capture_output=True,text=True,timeout=18,
            env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        v=json.loads(r.stdout) if r.returncode==0 else dict(status="failure",error=r.stderr[-300:].replace(str(Path.cwd()),"[checkout]"))
    except subprocess.TimeoutExpired:v=dict(status="timeout",cap_seconds=18)
    except Exception as exc:v=dict(status="failure",error=str(exc))
    return seed,route,v

def main(path,holdout,refined_only,portfolio_only,fresh):
    seeds=list(range(38200,38206)) if fresh else list(range(38000,38012)) if not holdout else list(range(38100,38106))
    cases=[(seed,route) for seed in seeds for route in (["portfolio"] if portfolio_only else ["refined"] if refined_only else ["flow","refined","portfolio","r37","aer-mps","aer-mps-dfs"]+(["aer-dense"] if fixture(seed)["n"]<=20 else []))]
    rows={s:dict(seed=s,n=fixture(s)["n"],family=fixture(s)["family"],native_ops=len(fixture(s)["ops"]),routes={}) for s in seeds}
    def save():
        path.write_text(json.dumps(dict(holdout=holdout,rows=list(rows.values())),indent=2)+"\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(run,*c) for c in cases]
        for fut in concurrent.futures.as_completed(futures):
            seed,route,r=fut.result();rows[seed]["routes"][route]=r
            print(seed,route,r["status"],r.get("admitted"),r.get("seconds"),flush=True);save()
    for item in rows.values():
        routes=item["routes"]
        ref=next((routes[k] for k in ("aer-dense","aer-mps-dfs","aer-mps") if routes.get(k,{}).get("status")=="ok"),None)
        if ref:
            for name,r in routes.items():
                if "values" not in r:continue
                errors=[abs(a-b) for a,b in zip(r["values"],ref["values"]) if a is not None]
                r["max_error"]=max(errors,default=0.)
                if "intervals" in r:
                    r["external_enclosed_with_1e-8"]=all(v is None or v[0]-1e-8<=b<=v[1]+1e-8 for v,b in zip(r["intervals"],ref["values"]))
                assert r["max_error"]<=1e-8,(item["seed"],name,r["max_error"])
    save()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--holdout",action="store_true");p.add_argument("--child",nargs=2);p.add_argument("--refined-only",action="store_true");p.add_argument("--portfolio-only",action="store_true");p.add_argument("--fresh",action="store_true");a=p.parse_args()
    if a.child:
        seed,route=a.child
        try:print(json.dumps(child(int(seed),route)))
        except Exception as exc:print(json.dumps(dict(status="failure",error=f"{type(exc).__name__}: {exc}")))
    else:main(a.out,a.holdout,a.refined_only,a.portfolio_only,a.fresh)
