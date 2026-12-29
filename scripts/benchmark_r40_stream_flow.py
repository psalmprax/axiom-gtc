"""Equal configured cap benchmark; native streamed logical peak and process RSS."""
import argparse,concurrent.futures,json,os,resource,subprocess,sys,time
from pathlib import Path
from axiom_gtc.continuous_heisenberg import certified_trig
from axiom_gtc.r38_pauli_flow_refined import observables_flow
from axiom_gtc.r39_shared_portfolio import observables_shared_portfolio
from axiom_gtc.r40_stream_flow import observables_streamed_flow
from benchmark_r39_shared_flow import fixture
from benchmark_r38_pauli_flow import reorder
from benchmark_r37_external import _aer_child

BUDGETS={"tight":8192,"moderate":65536,"loose":524288}
def child(seed,route,budget):
    f=fixture(seed);n=f["n"]
    if route.startswith("aer"):
        r=_aer_child(reorder(f),"aer-mps") if route=="aer-mps-dfs" else _aer_child(f,route)
        return {**r,"rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if route=="gate":
        from benchmark_r38_gate_tensor_reference import one
        t=time.perf_counter();rows=[]
        for obs in f["obs"]:
            try:v,peak,work,gates=one(n,f["ops"],obs);rows.append(dict(status="ok",value=v,peak=peak,work=work))
            except (MemoryError,ValueError) as exc:rows.append(dict(status="refused",reason=str(exc)))
        return dict(status="ok" if all(r["status"]=="ok" for r in rows) else "refused",
            admitted=sum(r["status"]=="ok" for r in rows),values=[r.get("value") for r in rows],seconds=time.perf_counter()-t,
            peak_table_entries=max((r.get("peak",0) for r in rows),default=0),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    certified_trig.cache_clear();start=time.perf_counter()
    engine={"r38":observables_flow,"r39":observables_shared_portfolio,"r40":observables_streamed_flow}[route]
    r=engine(n,f["ops"],f["obs"],max_live_entries=budget,max_table_entries=min(1<<16,budget))
    vals=r["results"]
    if route=="r38":
        extra=dict(peak_live_entries=max((v.get("peak_live_entries",0) for v in vals),default=0),
            peak_table_entries=max((v.get("peak_table_entries",0) for v in vals),default=0),
            estimated_ring_products=sum(v.get("estimated_ring_products",0) for v in vals))
    else:
        extra={k:r[k] for k in ("peak_live_entries","peak_table_entries","estimated_ring_products")}
        if route=="r40":extra.update(native=r.get("native"),attempts=r.get("attempts",[]))
    return dict(status="ok" if r["admitted"] else "refused",admitted=sum(v["admitted"] for v in vals),
        seconds=time.perf_counter()-start,values=[v.get("estimate") if v["admitted"] else None for v in vals],
        intervals=[[v["lower"],v["upper"]] if v["admitted"] else None for v in vals],
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**extra)
def run(seed,route,budget,timeout):
    try:
        r=subprocess.run([sys.executable,__file__,"--child",str(seed),route,str(budget)],capture_output=True,text=True,timeout=timeout,
            env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        v=json.loads(r.stdout) if r.returncode==0 else dict(status="failure",error=r.stderr[-240:].replace(str(Path.cwd()),"[checkout]"))
    except subprocess.TimeoutExpired:v=dict(status="timeout",cap_seconds=timeout)
    except Exception as exc:v=dict(status="failure",error=str(exc))
    return seed,route,v
def main(path,panel,budget,workers,references):
    seeds=(list(range(38000,38012))+list(range(38100,38106))+list(range(38200,38206))+
           list(range(39000,39012))+list(range(39100,39106))) if panel=="frozen" else list(range(40000,40012)) if panel=="new" else list(range(40100,40106))
    cases=[]
    for seed in seeds:
        f=fixture(seed);n=f["n"]
        routes=["gate"]+(["aer-mps","aer-mps-dfs"] if n<=63 else [])+(["aer-dense"] if n<=20 else []) if references else ["r38","r39","r40"]
        cases.extend((seed,v) for v in routes)
    rows={s:dict(seed=s,n=fixture(s)["n"],family=fixture(s)["family"],queries=len(fixture(s)["obs"]),routes={}) for s in seeds}
    def save():path.write_text(json.dumps(dict(panel=panel,budget=budget,references=references,rows=list(rows.values())),indent=2)+"\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run,s,k,budget,25 if references else 20) for s,k in cases]
        for fut in concurrent.futures.as_completed(futures):
            seed,route,r=fut.result();rows[seed]["routes"][route]=r
            print(seed,route,r["status"],r.get("admitted"),r.get("seconds"),r.get("peak_live_entries"),flush=True);save()
    if not references:
        for item in rows.values():
            routes=item["routes"];r=routes.get("r40",{})
            assert r.get("peak_live_entries",0)<=budget
            for k,b in routes.items():
                if k=="r40":continue
                for a,y,v in zip(r.get("values",()),b.get("values",()),r.get("intervals",())):
                    if a is None or y is None:continue
                    assert abs(a-y)<1e-8 and v[0]-1e-8<=y<=v[1]+1e-8,(item["seed"],k,a,y)
    save()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--panel",choices=("frozen","new","holdout"),default="frozen")
    p.add_argument("--budget",choices=tuple(BUDGETS),default="tight");p.add_argument("--workers",type=int,default=3);p.add_argument("--references",action="store_true");p.add_argument("--child",nargs=3);a=p.parse_args()
    if a.child:
        seed,route,budget=a.child
        try:print(json.dumps(child(int(seed),route,int(budget))))
        except Exception as exc:print(json.dumps(dict(status="failure",error=f"{type(exc).__name__}: {exc}")))
    else:main(a.out,a.panel,BUDGETS[a.budget],a.workers,a.references)
