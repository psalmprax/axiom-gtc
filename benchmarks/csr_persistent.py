"""Frozen inputs, prepared CSR operands and canonical CSR outputs on both sides.

This measures the prepared-operand API, not COO conversion or end-to-end time.
Each sample checks its result digest outside the timed interval. Exact integer
semantics hold for these small coefficients as in sparse_frozen.py.
"""
import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from sparse_frozen import CASES, fixture, digest

REPEATS = 3
METHODS = ('gtc', 'scipy')


def sample(library, method, n, percent):
    a,b=fixture(n,percent)
    if method=='gtc':
        from axiom_gtc import NativeEngine, SparseTensor, CSRMatrixI64
        e=NativeEngine(library)
        x,y=(CSRMatrixI64.from_sparse(SparseTensor((n,n),v)) for v in (a,b))
        t=time.perf_counter_ns()
        result=e.csr_matmul_i64(x,y,max_multiplications=10_000_000)
        elapsed=time.perf_counter_ns()-t
        entries=result.to_sparse().entries
        version='ABI 10 CSR extension'
    else:
        import numpy as np
        import scipy
        from scipy.sparse import csr_matrix
        def make(items):
            rows,cols=zip(*(ix for ix,_ in items))
            return csr_matrix((np.array([v for _,v in items],dtype=np.int64),(rows,cols)),shape=(n,n))
        x,y=make(a),make(b)
        t=time.perf_counter_ns()
        result=x@y
        result.sum_duplicates()
        result.eliminate_zeros()
        result.sort_indices()
        elapsed=time.perf_counter_ns()-t
        coo=result.tocoo()
        entries=sorted(((int(i),int(j)),int(v)) for i,j,v in zip(coo.row,coo.col,coo.data))
        version=scipy.__version__
    return dict(n=n,percent=percent,method=method,ns=elapsed,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                nnz=len(entries),digest=digest(entries),version=version)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('library');p.add_argument('--sample',choices=METHODS)
    p.add_argument('--n',type=int);p.add_argument('--percent',type=int)
    args=p.parse_args()
    if args.sample:
        if (args.n,args.percent) not in CASES: p.error('not a frozen fixture')
        print(json.dumps(sample(args.library,args.sample,args.n,args.percent)));return
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    rows=[]
    for n,percent in CASES:
        a,b=fixture(n,percent);lookup={};out={}
        for (k,j),v in b:lookup.setdefault(k,[]).append((j,v))
        for (i,k),v in a:
            for j,w in lookup.get(k,[]):out[i,j]=out.get((i,j),0)+v*w
        expected=digest(sorted((ix,v) for ix,v in out.items() if v))
        for repeat in range(REPEATS):
            for method in (METHODS if repeat%2==0 else METHODS[::-1]):
                cmd=[sys.executable,__file__,args.library,'--sample',method,'--n',str(n),'--percent',str(percent)]
                row=json.loads(subprocess.check_output(cmd,text=True,env=env,timeout=60))
                if row['digest']!=expected:raise ArithmeticError('oracle mismatch')
                rows.append(row)
    summary=[]
    for n,percent in CASES:
        for method in METHODS:
            group=[r for r in rows if (r['n'],r['percent'],r['method'])==(n,percent,method)]
            summary.append(dict(n=n,percent=percent,method=method,median_ms=statistics.median(r['ns'] for r in group)/1e6,max_rss_kib=max(r['rss_kib'] for r in group)))
    print(json.dumps(dict(repeats=REPEATS,python=sys.version,platform=platform.platform(),rows=rows,summary=summary),indent=2))


if __name__=='__main__':main()
