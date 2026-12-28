import json,time,statistics,argparse
from pathlib import Path
import numpy as np
from axiom_gtc.proof_guided_geometry import ProofGeometry
from benchmark_proof_geometry_r35 import small_ops,wide_ops,dense_step

def run(n,d,ops,static,backend):
    t=time.perf_counter();a=ProofGeometry(n,d,backend=backend)
    if static:
        for op in ops:a.refine(op[1])
        a.trace=[a.state.size]
    for op in ops:a.apply(op)
    return a,time.perf_counter()-t

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    small=[]
    for seed in list(range(35000,35024))+list(range(35100,35112)):
        d=2+seed%3;n={2:8,3:5,4:4}[d];ops=small_ops(seed,n,d)
        a=ProofGeometry(n,d,backend="generator");ref=np.zeros((d,)*n,complex);ref[(0,)*n]=1
        e=[]
        for op in ops:
            a.apply(op);ref=dense_step(ref,op);e.append(float(np.max(abs(a.amplitudes()-ref))))
        assert max(e)<1e-10
        small.append(dict(seed=seed,n=n,d=d,errors=e))
    wide=[]
    for seed,n,d in [(35064,64,2),(35065,64,2),(35018,18,3),(35019,18,3)]:
        ops=wide_ops(seed,n,d); routes={};base,_=run(n,d,ops,True,"recurrence");g0,s0=base.canonical()
        for backend in ("recurrence","generator"):
            for static in (False,True):
                times=[];errs=[]
                for _ in range(3):
                    a,t=run(n,d,ops,static,backend);g,s=a.canonical();assert g==g0
                    e=float(np.max(abs(s-s0)));assert e<1e-10;errs.append(e);times.append(t)
                routes[backend+("_static" if static else "_dynamic")]=dict(times=times,median=statistics.median(times),maxerr=max(errs),max_matrix_or_nnz=a.max_gate_matrix_entries,trace=a.trace)
        wide.append(dict(n=n,d=d,seed=seed,routes=routes))
        print(seed,{k:(round(v['median'],5),v['max_matrix_or_nnz']) for k,v in routes.items()},flush=True)
    args.out.write_text(json.dumps(dict(small=small,wide=wide,scope="second-stage generator route; synthetic exact-structure circuits"),indent=2)+"\n")
    print("dense max error",max(max(r['errors']) for r in small),flush=True)
if __name__=="__main__":main()
