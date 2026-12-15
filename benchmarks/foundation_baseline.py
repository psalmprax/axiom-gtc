"""Linux exact-semantic baseline; fresh process per sample, no speedup claims.
Run: PYTHONPATH=src python benchmarks/foundation_baseline.py /path/to/lib.so
"""
import argparse
import hashlib
import json
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
from axiom_gtc import NativeEngine, Tensor, contract, adaptive_contract, as_dense, as_sparse


def sample(library, method, density, n):
    rng=random.Random(9217)
    def data():
        return [rng.choice((-3,-2,-1,1,2,3)) if rng.random()<density else 0 for _ in range(n*n)]
    a,b=Tensor((n,n),data()),Tensor((n,n),data())
    engine=NativeEngine(library) if method in ('native','adaptive','sparse') else None
    t=time.perf_counter_ns()
    if method=='reference': result=contract(a,b,[1],[0])
    elif method=='native': result=engine.contract(a,b,[1],[0])
    elif method=='adaptive': result=as_dense(adaptive_contract(engine,a,b,[1],[0])[0])
    elif method=='sparse': result=as_dense(engine.contract_sparse(as_sparse(a),as_sparse(b),[1],[0]))
    elif method=='sympy':
        import sympy
        m=sympy.Matrix(n,n,a.data)*sympy.Matrix(n,n,b.data)
        result=Tensor((n,n),[int(x) for x in m])
    else: raise ValueError('invalid method')
    elapsed=time.perf_counter_ns()-t
    digest=hashlib.sha256(','.join(str(x) for x in result.data).encode()).hexdigest()
    return {'elapsed_ns':elapsed,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sha256':digest}


def main():
    p=argparse.ArgumentParser();p.add_argument('library');p.add_argument('--sample',choices=['reference','native','adaptive','sparse','sympy']);p.add_argument('--density',type=float,default=1);p.add_argument('--size',type=int,default=32);p.add_argument('--repeats',type=int,default=3);args=p.parse_args()
    if not 1<=args.size<=64 or not 1<=args.repeats<=20 or not 0<=args.density<=1: p.error('invalid bounded workload')
    if args.sample:
        print(json.dumps(sample(args.library,args.sample,args.density,args.size)));return
    methods=['reference','native','adaptive','sparse']
    try: import sympy; methods.append('sympy'); sympy_version=sympy.__version__
    except ImportError: sympy_version=None
    rows=[]
    for density in (1.0,0.1,0.01):
        expected=None
        for method in methods:
            samples=[json.loads(subprocess.check_output([sys.executable,*(['-S'] if sys.flags.no_site else []),__file__,args.library,'--sample',method,'--density',str(density),'--size',str(args.size)],text=True,timeout=60)) for _ in range(args.repeats)]
            for s in samples:
                if expected is None: expected=s['sha256']
                if s['sha256']!=expected: raise ArithmeticError('different exact result')
            rows.append({'density':density,'method':method,'median_ms':statistics.median(s['elapsed_ns'] for s in samples)/1e6,'max_peak_rss_kib':max(s['peak_rss_kib'] for s in samples),'samples':samples})
    print(json.dumps({'python':sys.version,'platform':platform.platform(),'sympy':sympy_version,'size':args.size,'repeats':args.repeats,'rows':rows},indent=2))

if __name__=='__main__': main()
