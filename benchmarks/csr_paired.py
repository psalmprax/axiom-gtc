"""Warm-process paired benchmark: frozen cases plus predeclared holdouts.
Run in each matching source checkout; compare the JSON reports.
"""
import argparse
import json
import platform
import resource
import statistics
import time
from sparse_frozen import CASES, fixture, digest

HOLDOUTS = ((128, 3), (512, 1))
REPEATS = 5


def run(library):
    import numpy as np
    import scipy
    from scipy.sparse import csr_matrix
    from axiom_gtc import NativeEngine, SparseTensor, CSRMatrixI64
    e = NativeEngine(library)
    results = []
    for n, percent in (*CASES, *HOLDOUTS):
        a, b = fixture(n, percent)
        lookup, out = {}, {}
        for (k,j),v in b: lookup.setdefault(k,[]).append((j,v))
        for (i,k),v in a:
            for j,w in lookup.get(k,[]): out[i,j] = out.get((i,j),0)+v*w
        expected = digest(sorted((ix,v) for ix,v in out.items() if v))
        assert n*49 < 2**63
        def gprep(items): return CSRMatrixI64.from_sparse(SparseTensor((n,n),items))
        def sprep(items):
            row,col=zip(*(ix for ix,_ in items))
            return csr_matrix((np.array([v for _,v in items],dtype=np.int64),(row,col)),shape=(n,n))
        ga,gb=gprep(a),gprep(b)
        sa,sb=sprep(a),sprep(b)
        def scipy_csr(x,y):
            z=x@y; z.sum_duplicates(); z.eliminate_zeros(); z.sort_indices(); return z
        def scipy_entries(z):
            t=z.tocoo(); return sorted(((int(i),int(j)),int(v)) for i,j,v in zip(t.row,t.col,t.data) if v)
        def gtc_end():
            z=e.contract_sparse(SparseTensor((n,n),a),SparseTensor((n,n),b),[1],[0],max_multiplications=10_000_000)
            return [(ix,int(v)) for ix,v in z.entries]
        def scipy_end(): return scipy_entries(sprep(a)@sprep(b))
        def gtc_prepared(): return e.csr_matmul_i64(ga,gb,max_multiplications=10_000_000)
        def scipy_prepared(): return scipy_csr(sa,sb)
        funcs={'gtc_end':gtc_end,'scipy_end':scipy_end,'gtc_prepared':gtc_prepared,'scipy_prepared':scipy_prepared}
        def verify(name,result):
            if name=='gtc_prepared': result=result.to_sparse().entries
            elif name=='scipy_prepared': result=scipy_entries(result)
            if digest(result)!=expected: raise ArithmeticError('oracle mismatch')
        for name,fn in funcs.items(): verify(name,fn())
        for repeat in range(REPEATS):
            for name in (list(funcs) if repeat%2==0 else list(reversed(funcs))):
                t=time.perf_counter_ns(); result=funcs[name](); elapsed=time.perf_counter_ns()-t
                verify(name,result)
                results.append(dict(n=n,percent=percent,method=name,repeat=repeat,ns=elapsed,digest=expected))
    summary=[]
    for n,p in (*CASES,*HOLDOUTS):
        for method in ('gtc_end','scipy_end','gtc_prepared','scipy_prepared'):
            values=[r['ns'] for r in results if (r['n'],r['percent'],r['method'])==(n,p,method)]
            summary.append(dict(n=n,percent=p,method=method,median_ms=statistics.median(values)/1e6,min_ms=min(values)/1e6,max_ms=max(values)/1e6))
    return dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,platform=platform.platform(),repeats=REPEATS,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=results,summary=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library');args=p.parse_args()
    print(json.dumps(run(args.library),indent=2))
