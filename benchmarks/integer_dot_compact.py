"""Compare compact exact dot on dense-source and native sparse-source inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import flint

from axiom_gtc import (NativeEngine, prepare_binary_dot_operand, prepare_compact_dot_operand,
                       prepare_sparse_dot_operand)
from integer_dot_binary_reuse import fixtures, TRIALS, SEED


def case_methods(engine, family, lefts, right):
    n=len(right)
    def support(values):
        return tuple((i,v) for i,v in enumerate(values) if v)
    indexed_right=dict(support(right))
    indexed_left=tuple(map(support,lefts))
    fixed=prepare_binary_dot_operand(right)
    compact=prepare_compact_dot_operand(right)
    fr=flint.fmpz_mat(n,1,right)
    fixed_left=tuple(map(prepare_binary_dot_operand,lefts))
    compact_left=tuple(map(prepare_compact_dot_operand,lefts))
    flint_left=tuple(flint.fmpz_mat(1,n,a) for a in lefts)
    staged={
        'fixed_rhs':lambda i:engine.dot_binary(prepare_binary_dot_operand(lefts[i]),fixed),
        'compact_rhs':lambda i:engine.dot_compact(prepare_compact_dot_operand(lefts[i]),compact),
        'flint_rhs':lambda i:int((flint.fmpz_mat(1,n,lefts[i])*fr)[0,0]),
        'fixed_both':lambda i:engine.dot_binary(fixed_left[i],fixed),
        'compact_both':lambda i:engine.dot_compact(compact_left[i],compact),
        'flint_both':lambda i:int((flint_left[i]*fr)[0,0]),
        'python_indexed_rhs':lambda i:sum(v*indexed_right.get(j,0) for j,v in enumerate(lefts[i]) if v),
    }
    if family=='sparse-wide':
        staged['compact_sparse_source']=lambda i:engine.dot_compact(
            prepare_sparse_dot_operand(n,indexed_left[i]),compact)
        staged['python_sparse_source']=lambda i:sum(v*indexed_right.get(j,0) for j,v in indexed_left[i])
    return staged,dict(fixed_bytes=fixed.packed_payload_bytes,compact_bytes=compact.packed_payload_bytes,
                       decimal_bytes=sum(len(str(v))+1 for v in right))


def benchmark(engine, family, lefts, right):
    truth=[sum(x*y for x,y in zip(a,right,strict=True)) for a in lefts]
    arms,bytes_used=case_methods(engine,family,lefts,right)
    names=tuple(arms)
    samples={key:[] for key in arms}
    for t in range(TRIALS+1):
        for name in names[t%len(names):]+names[:t%len(names)]:
            start=perf_counter_ns()
            v=[arms[name](i) for i in range(len(lefts))]
            elapsed=perf_counter_ns()-start
            if v!=truth:
                raise RuntimeError(f'{family}, {name}: exact output differs')
            if t:
                samples[name].append(elapsed)
    return dict(case=family,length=len(right),frames=len(lefts),right_payload=bytes_used,
                fixture_sha256=sha256(repr((lefts,right)).encode()).hexdigest(),
                methods={name:dict(samples_ns=xs,median_ns=median(xs)) for name,xs in samples.items()})


def measure_memory(engine, mode, family, method):
    import resource
    import sys
    import tracemalloc
    _,lefts,right=next(case for case in fixtures() if case[0]==family)
    want=[sum(x*y for x,y in zip(a,right,strict=True)) for a in lefts]
    n=len(right)
    if mode=='trace':
        tracemalloc.start()
    if method=='fixed':
        p=prepare_binary_dot_operand(right)
        fn=lambda a:engine.dot_binary(prepare_binary_dot_operand(a),p)
    elif method=='compact':
        p=prepare_compact_dot_operand(right)
        fn=lambda a:engine.dot_compact(prepare_compact_dot_operand(a),p)
    elif method=='flint':
        p=flint.fmpz_mat(n,1,right)
        fn=lambda a:int((flint.fmpz_mat(1,n,a)*p)[0,0])
    else:
        raise ValueError('unknown memory benchmark arm')
    for _ in range(3):
        if [fn(a) for a in lefts]!=want:
            raise RuntimeError('memory measurement disagrees with exact dot oracle')
    if mode=='trace':
        mem={'python_peak_traced_bytes':tracemalloc.get_traced_memory()[1]}
    else:
        scale=1 if sys.platform=='darwin' else 1024
        mem={'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*scale}
    return dict(case=family,method=method,**mem)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=Path('build/native/libaxiom_gtc_native.so'))
    parser.add_argument('--memory',nargs=3,metavar=('MODE','CASE','METHOD'))
    args=parser.parse_args()
    engine=NativeEngine(args.native)
    if args.memory:
        print(json.dumps(measure_memory(engine,*args.memory)))
        return
    print(json.dumps(dict(seed=SEED,trials=TRIALS,python=platform.python_version(),
                          machine=platform.machine(),flint=flint.__version__,
                          libflint=str(flint.__FLINT_VERSION__)),separators=(',',':')))
    for name,lefts,right in fixtures():
        print(json.dumps(benchmark(engine,name,lefts,right),separators=(',',':')))


if __name__=='__main__':
    main()
