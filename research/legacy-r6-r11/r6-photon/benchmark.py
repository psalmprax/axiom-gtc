import hashlib,json,random,time,statistics,tracemalloc,sys
from pathlib import Path
from frontier import *

def measure(fn,n=3,trace=True):
    times=[]
    for _ in range(n):
        amp.cache_clear();t=time.perf_counter();res=fn();times.append(time.perf_counter()-t)
    peak=None
    if trace:
        amp.cache_clear();tracemalloc.start();res=fn();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return res,{"seconds":times,"median_seconds":statistics.median(times),"peak_python_bytes":peak}

def random_panel(n,seed,k):
    rg=random.Random(seed); qs=[]
    for _ in range(k):
        q=list(n.inputs)
        for layer in n.layers:
            for i,j,g in layer:
                a,b=q[i],q[j]
                x=rg.choice([x for x in range(a+b+1) if amp(g,a,b,x)])
                q[i]=x;q[j]=a+b-x
        qs.append(tuple(q))
    return qs

def run(m,depth,inputs,complex_,seed):
    layers=ring_layers(m,depth,complex_); n=Network(layers,inputs);qs=random_panel(n,seed,16)
    def direct():
        g,p=Network(layers,inputs).propagate(cap=400000)
        return g,p,[g.get(q,0) for q in qs]
    def compact():
        net=Network(layers,inputs)
        return [net.query(q) for q in qs]
    (g,peak,ref),dt=measure(direct)
    cs,ct=measure(compact)
    assert [as_gi(c) for c,_ in cs]==[as_gi(c) for c in ref]
    mass=sum(Fraction(norm2(c)*fprod(q),n.denominator) for q,c in g.items())
    assert mass==1
    # Fresh nonzero supports selected independently from explicit dictionary.
    keys=sorted(g)
    rg=random.Random(seed+10000)
    extra=rg.sample(keys,min(32,len(keys)))
    assert all(as_gi(n.query(q)[0])==as_gi(g[q]) for q in extra)
    return {"modes":m,"depth":depth,"photons":sum(inputs),"complex":complex_,"seed":seed,"query_count":len(qs),"nonzero":sum(bool(c) for c,_ in cs),"reference_final_rows":len(g),"reference_peak_rows":peak,"reference_exact_mass":str(mass),"extra_reference_support_checks":len(extra),"direct":dt,"compact":ct,"time_ratio":dt["median_seconds"]/ct["median_seconds"],"python_peak_ratio":dt["peak_python_bytes"]/ct["peak_python_bytes"],"max_factor_rows":max(s["peak_rows"] for _,s in cs),"max_frontier_variables":max(s["max_frontier_variables"] for _,s in cs)}

def main():
    report={"scope":"ideal passive connected multi-layer matchings exact Gaussian integer amplitudes; bounded low-frontier output queries",
            "source_sha256":{f:hashlib.sha256((Path(f) if Path(f).exists() else Path("../photon-common")/f).read_bytes()).hexdigest() for f in ("frontier.py","test_frontier.py","benchmark.py")}}
    report["cases"]=[]
    for i,(m,d,inp,c) in enumerate([(6,4,(1,0)*3,True),(10,4,(1,0)*5,True),(10,3,(1,1)*5,False),(12,5,(1,0)*6,False),(14,4,(1,0)*7,False)]):
        result=run(m,d,inp,c,6300+i);report["cases"].append(result)
        print(f"Finished {m} modes depth {d}: {result['time_ratio']:.2f}x",file=sys.stderr,flush=True)
    large=[]
    for m,d in ((64,4),(64,5),(96,4)):
        n=Network(ring_layers(m,d,True),(1,0)*(m//2))
        qs=random_panel(n,6300+m+d,8)
        cs,t=measure(lambda:[n.query(q,cap=100000) for q in qs],n=3)
        large.append({"modes":m,"depth":d,"photons":sum(n.inputs),"query_count":len(qs),"nonzero":sum(bool(c) for c,_ in cs),"max_factor_rows":max(s["peak_rows"] for _,s in cs),"max_frontier_variables":max(s["max_frontier_variables"] for _,s in cs),"timing":t,"coefficients":[[as_gi(c).re,as_gi(c).im] for c,_ in cs],"full_reference":"not run; no measured ratio nor full support"})
        print(f"Finished large {m} modes depth {d}",file=sys.stderr,flush=True)
    report["larger"]=large
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
