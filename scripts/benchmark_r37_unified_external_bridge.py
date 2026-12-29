"""Exploratory integrated route replay on separately frozen external cases."""
import argparse,json,time
from pathlib import Path
from axiom_gtc.continuous_heisenberg import compile_continuous
from axiom_gtc.r37_bidirectional import unified_expectations
from benchmark_r37_external import fixture
def main():
    q=argparse.ArgumentParser();q.add_argument("--out",type=Path,required=True);a=q.parse_args()
    root=Path(__file__).resolve().parents[1];lib=root/'native/r37_observables/bin/linux-x86_64/libr37_correlations.so';rows=[]
    for seed in range(37000,37012):
        f=fixture(seed);t=time.perf_counter();p=compile_continuous(f['n'],f['ops']);setup=time.perf_counter()-t
        r=unified_expectations(p,f['obs'],library=lib)
        rows.append(dict(seed=seed,n=f['n'],family=f['family'],compile_seconds=setup,unified=r))
        print(seed,f['n'],r['selected_route'],r['admitted'],r['total_seconds'],flush=True)
        a.out.write_text(json.dumps(dict(rows=rows,scope="exploratory unified replay on independent frozen external fixture IDs"),indent=2)+"\n")
if __name__=="__main__":main()
