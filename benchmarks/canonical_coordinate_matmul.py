"""Exact scoped 2D plan setup under three seeded support topologies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import process_time_ns

from axiom_gtc import NativeEngine, prepare_canonical_coordinate_matmul
from projected_matrix_market import oracle, scipy_word
from projected_sparse_plan import indexed_pushdown, prepared

CONFIGS=((1536,6,64,'scatter',90217),(1536,10,1536,'band',78671),(1536,14,2048,'cluster',82123))
REPS=32


def case(n,d,count,kind,seed):
    rng=Random(seed);left=[];right=[];queries=set()
    def positions(i):
        if kind=='cluster':
            start=i//16*16
            return rng.sample(range(start,start+16),d)
        if kind=='band':
            return [(i+j)%n for j in rng.sample(range(-24,25),d)]
        return rng.sample(range(n),d)
    for i in range(n):
        left.extend((i,k) for k in sorted(positions(i)))
        right.extend((i,k) for k in sorted(positions(i)))
        if kind=='cluster':
            start=i//16*16
            queries.update((i,k) for k in rng.sample(range(start,start+16),4))
    if not queries:
        queries.update(divmod(flat,n) for flat in rng.sample(range(n*n),count))
    q=tuple(sorted(queries)[:count])
    frames=tuple((tuple(rng.randrange(-17,18) for _ in left),
                  tuple(rng.randrange(-17,18) for _ in right)) for _ in range(8))
    return kind,(n,n),(n,n),tuple(left),tuple(right),q,frames


def benchmark(case,engine):
    _,ash,bsh,a,b,q,frames=case
    def canonical():
        p=prepare_canonical_coordinate_matmul(ash,bsh,a,b,output_coordinates=q)
        return (lambda left,right:p.execute(left,right,native=engine)),p.packed_payload_bytes
    arms={'indexed':lambda:indexed_pushdown(case),'scipy':lambda:scipy_word(case),
          'generic_native':lambda:prepared(case,True,engine,direct=True),'canonical_native':canonical}
    names=tuple(arms)
    out={}
    for name in names:
        t=process_time_ns()
        method,stored=arms[name]()
        setup=process_time_ns()-t
        out[name]=(method,dict(setup_ns=setup,payload_bytes=stored,samples_ns=[]))
    expected=[oracle(case,*f) for f in frames]
    for i in range(REPS+1):
        for name in names[i%len(names):]+names[:i%len(names)]:
            method,stat=out[name]
            t=process_time_ns()
            got=method(*frames[i%len(frames)])
            d=process_time_ns()-t
            if got!=expected[i%len(frames)]:
                raise RuntimeError(f'{case[0]}/{name}: independent oracle disagrees')
            if i:
                stat['samples_ns'].append(d)
    for _,stat in out.values():
        stat['median_ns']=median(stat['samples_ns'])
    return dict(case=case[0],stored=len(a),queries=len(q),
                fingerprint=sha256(repr(case).encode()).hexdigest(),
                methods={name:stat for name,(_,stat) in out.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=Path('build/native/libaxiom_gtc_native.so'))
    args=parser.parse_args()
    engine=NativeEngine(args.native)
    if engine._projected_terms_i64 is None:
        raise RuntimeError('native packed kernel required')
    print(json.dumps(dict(repeats=REPS,python=platform.python_version(),machine=platform.machine(),
                          native_sha256=sha256(args.native.read_bytes()).hexdigest(),configs=CONFIGS)))
    for cfg in CONFIGS:
        print(json.dumps(benchmark(case(*cfg),engine),separators=(',',':')))


if __name__=='__main__':
    main()
