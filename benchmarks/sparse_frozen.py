"""Frozen exact small-integer sparse matmul comparison (Linux, ABI 10)."""
import argparse
import hashlib
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time

CASES = ((64, 1), (64, 10), (256, 1), (256, 5))
SEED = 817203
REPEATS = 3
METHODS = ('gtc', 'scipy')


def fixture(n, percent):
    rng = random.Random(SEED + 100*n + percent)
    def matrix():
        indices = sorted(rng.sample(range(n*n), n*n*percent//100))
        return [(divmod(i, n), rng.choice((-7, -3, -1, 1, 3, 7))) for i in indices]
    return matrix(), matrix()


def digest(entries):
    return hashlib.sha256(json.dumps(entries, separators=(',', ':')).encode()).hexdigest()


def sample(library, method, n, percent):
    a, b = fixture(n, percent)
    # Every partial sum is bounded by n*49, so int64 is exact here.
    assert n*49 < 2**63
    if method == 'gtc':
        from axiom_gtc import NativeEngine, SparseTensor
        engine = NativeEngine(library)
        t = time.perf_counter_ns()
        x, y = SparseTensor((n,n), a), SparseTensor((n,n), b)
        result = engine.contract_sparse(x, y, [1], [0], max_multiplications=10_000_000)
        entries = [(ix, int(v)) for ix,v in result.entries]
        version = 'ABI 10'
    else:
        import numpy as np
        import scipy
        from scipy.sparse import csr_matrix
        def csr(data):
            row, col = zip(*(ix for ix,_ in data))
            return csr_matrix((np.array([v for _,v in data], dtype=np.int64), (row,col)), shape=(n,n))
        t = time.perf_counter_ns()
        result = (csr(a) @ csr(b)).tocoo()
        entries = sorted(((int(i),int(j)),int(v)) for i,j,v in zip(result.row,result.col,result.data) if v)
        version = scipy.__version__
    elapsed = time.perf_counter_ns()-t
    return dict(n=n, percent=percent, method=method, ns=elapsed,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                nnz=len(entries), digest=digest(entries), version=version)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library')
    p.add_argument('--sample', choices=METHODS)
    p.add_argument('--n', type=int)
    p.add_argument('--percent', type=int)
    args = p.parse_args()
    if args.sample:
        if (args.n,args.percent) not in CASES:
            p.error('not a frozen fixture')
        print(json.dumps(sample(args.library,args.sample,args.n,args.percent)))
        return
    rows = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for n, percent in CASES:
        a,b = fixture(n,percent)
        # Independently calculate a Python-int oracle, not a third timed path.
        lookup = {}
        for (k,j),v in b:
            lookup.setdefault(k,[]).append((j,v))
        out = {}
        for (i,k),v in a:
            for j,w in lookup.get(k,[]):
                out[i,j] = out.get((i,j),0)+v*w
        expected = digest(sorted((ix,v) for ix,v in out.items() if v))
        for repeat in range(REPEATS):
            for method in (METHODS if repeat%2==0 else METHODS[::-1]):
                cmd = [sys.executable,__file__,args.library,'--sample',method,'--n',str(n),'--percent',str(percent)]
                row = json.loads(subprocess.check_output(cmd,text=True,env=env,timeout=60))
                if row['digest'] != expected:
                    raise ArithmeticError('oracle mismatch')
                rows.append(row)
    summary = []
    for n,percent in CASES:
        for method in METHODS:
            group = [r for r in rows if (r['n'],r['percent'],r['method'])==(n,percent,method)]
            summary.append(dict(n=n,percent=percent,method=method,median_ms=statistics.median(r['ns'] for r in group)/1e6,max_rss_kib=max(r['rss_kib'] for r in group)))
    print(json.dumps(dict(seed=SEED,repeats=REPEATS,python=sys.version,platform=platform.platform(),rows=rows,summary=summary),indent=2))


if __name__ == '__main__':
    main()
