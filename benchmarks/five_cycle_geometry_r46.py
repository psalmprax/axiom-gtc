"""Reproducible five-cycle trace comparison; no asymptotic speedup claim."""
import argparse,json,statistics,time,platform,os
from math import prod
import numpy as np
from axiom_gtc.five_cycle_geometry import plan_cycle_trace,execute_cycle_trace,five_cycle_rank_bounds

CASES=[(4,4,4,4,4),(32,32,32,32,32),(128,128,128,128,128),
       (1,128,2,128,2),(4,160,8,128,16),(192,3,192,3,192),
       (96,12,48,8,64),(64,64,8,64,64),(2,2,128,128,128),
       (2,2,2,128,128),(24,80,40,120,32)]
EXPR='ea,ab,bc,cd,de->'


def path_cost(q,path):
    inds=[{(i-1)%5,i} for i in range(5)];total=0;adds=0
    for step in path[1:]:
        selected=set(step);union=set.union(*(inds[i] for i in step));rest=set().union(*(s for i,s in enumerate(inds) if i not in selected));out=union&rest
        m=prod(q[i] for i in union);total+=m;adds+=m-prod(q[i] for i in out)
        inds=[s for i,s in enumerate(inds) if i not in selected]+[out]
    return total,adds


def best_chain_cost(q):
    # Full matrix chain followed by trace; independently optimize each cyclic cut.
    def dp(d):
        m={}
        def go(i,j):
            if i==j:return 0
            if (i,j) not in m:m[i,j]=min(go(i,k)+go(k+1,j)+d[i]*d[k+1]*d[j+1] for k in range(i,j))
            return m[i,j]
        return go(0,4)
    return min((dp(tuple(q[(i-1+j)%5] for j in range(6))),i) for i in range(5))


def run():
    rng=np.random.default_rng(20261229);rows=[]
    for q in CASES:
        m=tuple(rng.integers(-2,3,(q[(i-1)%5],q[i])).astype(np.float64) for i in range(5))
        assert prod(q)*2**5<2**53 # integral arithmetic exactly representable here
        t=time.perf_counter_ns();p=plan_cycle_trace(q);planning_ns=time.perf_counter_ns()-t
        t=time.perf_counter_ns();ep,_=np.einsum_path(EXPR,*m,optimize='optimal');eplan_ns=time.perf_counter_ns()-t
        ec,ea=path_cost(q,ep);cc,ci=best_chain_cost(q);rotated=m[ci:]+m[:ci]
        fns={'cycle_checked':lambda:execute_cycle_trace(m,p),
             'native_einsum_optimal_preplanned':lambda:np.einsum(EXPR,*m,optimize=ep),
             'native_multi_dot_best_rotation':lambda:np.trace(np.linalg.multi_dot(rotated)),
             'native_fixed_chain':lambda:np.trace(m[0]@m[1]@m[2]@m[3]@m[4])}
        vals={k:float(v()) for k,v in fns.items()};assert len(set(vals.values()))==1,vals
        # All routes warmed then interleaved to reduce timing drift.
        for f in fns.values(): f()
        samples={k:[] for k in fns}
        keys=list(fns)
        for rep in range(31):
            for k in keys[rep%len(keys):]+keys[:rep%len(keys)]:
                f=fns[k];t=time.perf_counter_ns();f();samples[k].append(time.perf_counter_ns()-t)
        fixed=sum(q[-1]*q[i]*q[i+1] for i in range(4))
        b=five_cycle_rank_bounds(q)
        rows.append(dict(q=q,exact_value=next(iter(vals.values())),cycle_muls=p.multiplications,
            cycle_adds=p.additions,cycle_peak_logical_intermediate_elements=p.peak_intermediate_elements,
            optimal_einsum_muls=ec,optimal_einsum_adds=ea,multi_dot_best_cyclic_chain_muls=cc,
            fixed_chain_muls=fixed,cycle_plan_ns=planning_ns,native_einsum_plan_ns=eplan_ns,
            median_ns={k:int(statistics.median(v)) for k,v in samples.items()},
            rank_finite_lower_conditional=b.finite_rank_lower,rank_finite_naive_upper=b.finite_rank_naive_upper,
            rank_asymptotic_lower_power12=str(b.lower_power12),rank_asymptotic_upper_power12=str(b.upper_power12)))
    return dict(environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS')),seed=20261229,cases=rows,
                note='Exact represented integer fixture values in float64; execution comparison includes candidate validation and warm precomputed einsum path. Peak logical intermediate slots excludes backend scratch and input storage. Uniform rank exponent conditional on cited preprint; no finite decomposition constructed.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output');args=ap.parse_args();s=json.dumps(run(),indent=2)
    if args.output:open(args.output,'w').write(s+'\n')
    else:print(s)
