import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from axiom_gtc.continuous_heisenberg import compile_continuous,expectation
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.r37_bidirectional import unified_expectations
from benchmark_r37_bidirectional import case,dense_ref

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args()
    root=Path(__file__).resolve().parents[1];lib=root/'native/r37_observables/bin/linux-x86_64/libr37_correlations.so';rows=[]
    for i,seed in enumerate(range(37400,37412)):
        n=(8,10,12)[i%3];ops,obs,basis=case(seed,n,i%4);p=compile_continuous(n,ops);ref=dense_ref(n,ops,obs,basis)
        def direct():
            s=prepare_affine(p,basis=basis,max_coefficients=4096,max_work=10_000_000)
            vals=[s.expectation(x,z) for x,z in obs];return dict(admitted=all(x['admitted'] for x in vals),results=vals)
        def heis():
            vals=[expectation(p,x,z,basis=basis,max_terms=4096,max_work=10_000_000//len(obs)) for x,z in obs];return dict(admitted=all(x['admitted'] for x in vals),results=vals)
        routes={'native':lambda:unified_expectations(p,obs,basis=basis,library=lib),
                'portable':lambda:unified_expectations(p,obs,basis=basis),'direct':direct,'heisenberg':heis}
        r={}
        for name,f in routes.items():
            runs=[];value=None
            repeats=1 if name=='heisenberg' else 3
            for _ in range(repeats):
                t=time.perf_counter();v=f();runs.append(time.perf_counter()-t)
                for x,y in zip(v.get('results',[]),ref):assert x['lower']-2e-12<=y<=x['upper']+2e-12
                value=v
            r[name]=dict(admitted=value['admitted'],seconds=runs,median=statistics.median(runs),route=value.get('selected_route'),native_correlations=value.get('native_correlations'),walsh_transforms=value.get('walsh_transforms'))
        best=min(r[k]['median'] for k in ('direct','heisenberg') if r[k]['admitted'])
        rows.append(dict(seed=seed,n=n,obs=len(obs),routes=r,native_speedup=best/r['native']['median']))
        print(seed,n,[(k,round(v['median'],5)) for k,v in r.items()],rows[-1]['native_speedup'],flush=True)
        a.out.write_text(json.dumps(dict(rows=rows),indent=2)+"\n")
if __name__=="__main__":main()
