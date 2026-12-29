"""Fresh independent exact CRT Padé / extended Euclid comparison."""
import json,time,sys,random
from pathlib import Path
from statistics import median
from benchmark_r46_zerochart import panel,synd
from axiom_gtc.r45_projective import chart,peval,F,node_chart
from axiom_gtc.r46_zerochart import chart_error_values,euclidean_pade,solve_chart_pade
from collections import Counter

def main():
    rows=[];ratios=[]
    for e,k in panel(seed=464675):
        S=synd(e);Y=chart(S);err,N,D,rank=chart_error_values(Y);assert err==e
        # Both routes start from the same raw syndrome and return the same
        # normalized pair. Warm-up done above; alternate order every repeat.
        # Root scan excluded from both measurements.
        crt,eu=[],[]
        for rep in range(3):
            def a():
                start=time.perf_counter_ns();N1,D1,_=solve_chart_pade(chart(S));crt.append(time.perf_counter_ns()-start)
                assert (N1,D1)==(N,D)
            def b():
                start=time.perf_counter_ns();n,d,q=euclidean_pade(S);eu.append(time.perf_counter_ns()-start)
                assert (n,d)==(N,D)
                return q
            if rep%2:q=b();a()
            else:a();q=b()
        dt=median(crt);et=median(eu)
        ratios.append(dt/et if et else 0)
        rows.append(dict(weight=len(e),forced_initial_zero_nodes=k,degree=len(D)-1,rank=rank,quotient_degrees=q,crt_chart_pair_ns=dt,euclid_pair_ns=et))
    r=dict(scope='matched word-level pair reconstruction from raw syndrome, root scan excluded both',seed=464675,rows=rows,all_exact=len(rows),median_speed_ratio=median(ratios),total_speed_ratio=sum(r['crt_chart_pair_ns'] for r in rows)/sum(r['euclid_pair_ns'] for r in rows))
    Path(sys.argv[1]).write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items() if k!='rows'})
if __name__=='__main__':main()
