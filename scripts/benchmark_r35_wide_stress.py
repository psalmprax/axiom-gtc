import argparse,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.proof_guided_geometry import ProofGeometry,verify_split_certificate
from benchmark_proof_geometry_r35 import wide_ops

def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args();rows=[]
    for n,d,seed in [(128,2,35728),(32,3,35732),(16,4,35716),(64,3,35764)]:
        ops=wide_ops(seed,n,d);runs=[]
        for static in (False,True):
            t=time.perf_counter();g=ProofGeometry(n,d,backend="generator")
            if static:
                for op in ops:g.refine(op[1])
                g.trace=[g.state.size]
            for op in ops:g.apply(op)
            sec=time.perf_counter()-t
            assert all(verify_split_certificate(c) for c in g.split_certificates)
            groups,state=g.canonical();norm=float(abs(np.vdot(state,state)-1))
            assert norm<1e-10
            runs.append((groups,state,dict(static=static,seconds=sec,initial_entries=g.trace[0],peak_state_entries=max(g.trace),
                        total_state_entries=sum(g.trace),peak_generator_nnz=g.max_gate_matrix_entries,norm_error=norm,
                        split_certificates=g.split_certificates)))
        g,s,x=runs[0];g2,s2,y=runs[1];assert g==g2
        e=float(np.max(abs(s-s2)));assert e<1e-10
        rows.append(dict(n=n,d=d,seed=seed,dense_entries=d**n,max_amplitude_error=e,dynamic=x,static=y))
        print(n,d,e,x['initial_entries'],x['peak_state_entries'],x['peak_generator_nnz'],x['seconds'],y['seconds'],flush=True)
        a.out.write_text(json.dumps(dict(rows=rows,scope="structured exchangeable finite-level sectors, no general dense or hardware claim"),indent=2)+"\n")
if __name__=="__main__":main()
