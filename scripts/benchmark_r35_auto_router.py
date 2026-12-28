"""Final typed router replay with storage-bound selection and exact certificates."""
import argparse,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.proof_geometry_router import execute_geometry
from axiom_gtc.proof_guided_geometry import ProofGeometry
from benchmark_proof_geometry_r35 import wide_ops

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args();rows=[]
    for n,d,seed in [(64,2,35064),(64,2,35065),(18,3,35018),(18,3,35019),(128,2,35728),(32,3,35732),(16,4,35716),(64,3,35764)]:
        ops=wide_ops(seed,n,d);t=time.perf_counter();g=execute_geometry("finite-exchangeable",n,ops,local_dimension=d);sec=time.perf_counter()-t
        b=ProofGeometry(n,d,backend="generator")
        for op in ops:b.refine(op[1])
        for op in ops:b.apply(op)
        g1,s1=g.canonical();g2,s2=b.canonical();assert g1==g2
        e=float(np.max(abs(s1-s2)));assert e<1e-10
        rows.append(dict(n=n,d=d,seed=seed,relative_amplitude_error=e,seconds=sec,initial_entries=g.trace[0],
                         peak_entries=max(g.trace),peak_gate_storage_bytes=g.max_gate_storage_bytes,
                         static_sparse_gate_storage_bytes=b.max_gate_storage_bytes,certificate_count=len(g.split_certificates),route_trace=g.route_trace))
        print(rows[-1],flush=True)
    a.out.write_text(json.dumps(dict(rows=rows),indent=2)+"\n")
if __name__=="__main__":main()
