"""Exact profile selection on pinned public Matrix Market sparsity patterns."""
import argparse
from fractions import Fraction
from hashlib import sha256
import gzip
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import process_time_ns

import numpy as np
from scipy import __version__ as scipy_version
from scipy.sparse import csr_matrix

from axiom_gtc import (NativeEngine, ProjectionRouteProfile, coordinate_projection_profile_scope,
                       decode_projection_profiles, encode_projection_profiles,
                       select_projection_route)
from projected_sparse_plan import indexed_pushdown, prepared, tensor

MATRICES = {
    'bcsstk01':('567560f75b952d9c14c0d193ded5d80370d7ca26fe49f9e67deee55f22e55699',48,400),
    'west0479':('aa32caf765f8236338e4899ca8434fad56d524020b60a329671223e6c5d68027',479,1888),
    '1138_bus':('0544e52ed96893ae82c5a7f9051d662e04a1c27fe57768578de09932381fd963',1138,4054),
}
CASES = (
    ('bcsstk01','diagonal','word'),('bcsstk01','support','word'),
    ('bcsstk01','support','decimal'),
    ('west0479','scatter','word'),('west0479','support','word'),
    ('1138_bus','diagonal','word'),('1138_bus','support','word'),
)
SEED = 43811537
REUSE = (1,16,96)
TRIALS = 4


def read_matrix(path, fingerprint, size, stored):
    if path.stat().st_size>100_000 or sha256(path.read_bytes()).hexdigest()!=fingerprint:
        raise ValueError(f'{path.name}: public fixture fingerprint mismatch')
    with gzip.open(path,'rb') as f:
        data=f.read(500_001)
    if len(data)>500_000:
        raise ValueError('compressed fixture expands beyond its benchmark limit')
    header,*body=data.decode('ascii').splitlines()
    fields=header.lower().split()
    if fields[:4]!=['%%matrixmarket','matrix','coordinate','real'] or fields[4:] not in (['general'],['symmetric']):
        raise ValueError('unsupported benchmark matrix header')
    symmetric=fields[-1]=='symmetric'
    lines=[line for line in body if line.strip() and not line.startswith('%')]
    m,n,count=map(int,lines[0].split())
    if (m,n)!=(size,size) or count!=len(lines)-1:
        raise ValueError('unexpected benchmark matrix shape or entry count')
    result={}
    seen=set()
    for line in lines[1:]:
        r,c,raw=line.split()
        i,j=int(r)-1,int(c)-1
        if not (0<=i<m and 0<=j<n) or (symmetric and i<j) or (i,j) in seen:
            raise ValueError('unexpected fixture coordinate')
        seen.add((i,j))
        value=Fraction(raw)
        if value:
            result[i,j]=value
            if symmetric:
                result[j,i]=value
    if len(result)!=stored:
        raise ValueError('unexpected expanded support size')
    return result


def topology(root, matrix):
    fingerprint,n,stored=MATRICES[matrix]
    a=read_matrix(root/(matrix+'.mtx.gz'),fingerprint,n,stored)
    return n,a


def case_from(n, sparse, matrix, request, domain):
    rng=Random(int.from_bytes(sha256(f'{SEED}:{matrix}:{request}:{domain}'.encode()).digest()[:8],'little'))
    a_slots=tuple(sorted(sparse))
    b_slots=tuple(sorted((j,i) for i,j in a_slots))
    if request=='diagonal':
        query=tuple((i,i) for i in range(n))
    elif request=='scatter':
        query=tuple(divmod(x,n) for x in sorted(rng.sample(range(n*n),64)))
    else:
        columns=[[] for _ in range(n)]
        for i,k in a_slots:
            columns[k].append(i)
        candidates=sorted({(i,j) for column in columns for i in column for j in column})
        query=tuple(sorted(rng.sample(candidates,min(len(candidates),2048))))

    def frame(f):
        if domain=='word':
            return (tuple(rng.randrange(-17,18) for _ in a_slots),
                    tuple(rng.randrange(-17,18) for _ in b_slots))
        # Original exact textual values times bounded, deterministic factors.
        return (tuple(sparse[i,j]*(1 if f==0 else rng.randrange(-3,4)) for i,j in a_slots),
                tuple(sparse[j,i]*(1 if f==0 else rng.randrange(-3,4)) for i,j in b_slots))
    return (f'{matrix}/{request}/{domain}',(n,n),(n,n),a_slots,b_slots,query,tuple(frame(i) for i in range(8)))


def oracle(case, left, right):
    _,(n,_),_,a_slots,b_slots,query,_=case
    rows=[{} for _ in range(n)]
    columns=[{} for _ in range(n)]
    for (i,k),v in zip(a_slots,left,strict=True):
        rows[i][k]=v
    for (k,j),v in zip(b_slots,right,strict=True):
        columns[j][k]=v
    # Separate coordinate-wise dot computes only actual requested entry.
    return tuple(sum(v*columns[j].get(k,0) for k,v in rows[i].items()) for i,j in query)


def scipy_word(case):
    _, ash,bsh,a_slots,b_slots,query,_=case
    if ash[1]*17*17>2**63-1:
        raise ValueError('signed word accumulation bound exceeds int64')
    def shape_index(slots,shape):
        indices=np.array([j for _,j in slots],dtype=np.int32)
        indptr=np.zeros(shape[0]+1,dtype=np.int32)
        for i,_ in slots:
            indptr[i+1]+=1
        np.cumsum(indptr,out=indptr)
        return indices,indptr
    ia,pa=shape_index(a_slots,ash)
    ib,pb=shape_index(b_slots,bsh)
    rr,cc=np.array(query,dtype=np.int32).T
    def execute(a,b):
        # The fixed benchmark coefficient protocol is checked outside timing.
        left=csr_matrix((np.asarray(a,dtype=np.int64),ia,pa),shape=ash)
        right=csr_matrix((np.asarray(b,dtype=np.int64),ib,pb),shape=bsh)
        return tuple(map(int,np.asarray((left@right)[rr,cc]).ravel()))
    return execute,None


def measure(case, domain, engine, identity):
    name, ash,bsh,a_slots,b_slots,query,frames=case
    if domain=='word' and not all(type(v) is int and abs(v)<=17 for f in frames for arr in f for v in arr):
        raise ValueError('fixture coefficient outside checked SciPy int64 regime')
    expected=[oracle(case,*f) for f in frames]
    builders={'indexed':indexed_pushdown,
              'packed_python':lambda c:prepared(c,True,direct=True),
              'packed_native':lambda c:prepared(c,True,engine,direct=True)}
    if domain=='word':
        builders['scipy_word']=scipy_word
    arms=tuple(builders)
    a=tensor(ash,a_slots,(1,)*len(a_slots))
    b=tensor(bsh,b_slots,(1,)*len(b_slots))
    scope=coordinate_projection_profile_scope(
        a,b,(1,),(0,),query,implementation_sha256=identity[0],
        environment_sha256=identity[1],
        assumptions_sha256=sha256(repr((domain, arms,'exact projected tuple',frames[:4])).encode()).hexdigest())
    calib={tag:[] for tag in arms}
    profile_start=process_time_ns()

    def timed(fn, order):
        start=process_time_ns()
        results=[fn(*frames[k]) for k in order]
        t=process_time_ns()-start
        if results!=[expected[k] for k in order]:
            raise RuntimeError(f'{name}: independent oracle disagrees')
        return t

    for r in range(TRIALS):
        for tag in arms[r%len(arms):]+arms[:r%len(arms)]:
            now=process_time_ns()
            method,_=builders[tag](case)
            elapsed=process_time_ns()-now
            batch=[timed(method,(k,)*3) for k in range(4)]
            calib[tag].append((elapsed,batch))
    rows=[]
    for tag in arms:
        setups=[setup for setup,_ in calib[tag]]
        warm=[x for _,batch in calib[tag] for x in batch]
        rows.append(ProjectionRouteProfile(tag,scope,'cpu',(min(setups),max(setups)),
                                     (min(warm)//3,(max(warm)+2)//3)))
    calibration_ns=process_time_ns()-profile_start
    packed=encode_projection_profiles(rows)
    reuse_rows=decode_projection_profiles(packed,expected_scope=scope,expected_clock='cpu')
    output=[]
    for n in REUSE:
        decision=select_projection_route(reuse_rows,expected_calls=n,minimum_saving_bps=500)
        costs={tag:[] for tag in arms}
        for r in range(TRIALS):
            order=tuple(4+(r+i)%4 for i in range(n))
            for tag in arms[r%len(arms):]+arms[:r%len(arms)]:
                now=process_time_ns()
                method,_=builders[tag](case)
                setup=process_time_ns()-now
                costs[tag].append(setup+timed(method,order))
        medians={k:median(v) for k,v in costs.items()}
        picked=decision.route or 'indexed'
        output.append(dict(calls=n,choice=decision.route,reason=decision.reason,
                           cpu_ns=costs, regret=medians[picked]/min(medians.values()),
                           ratio_to_indexed=medians[picked]/medians['indexed']))
    return dict(case=name,shape=ash,stored=len(a_slots),queried=len(query),scope=scope,
                fixture_sha256=sha256(repr(case).encode()).hexdigest(),
                calibration_ns=calibration_ns,observations=calib,holdout=output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=Path('build/native/libaxiom_gtc_native.so'))
    parser.add_argument('--matrices',type=Path,required=True)
    arg=parser.parse_args()
    engine=NativeEngine(arg.native)
    sources=[Path(__file__),Path(__file__).with_name('projected_sparse_plan.py'),arg.native]
    build=sha256(b''.join(sha256(p.read_bytes()).digest() for p in sources)).hexdigest()
    env=sha256(repr((platform.platform(),platform.python_version(),scipy_version,np.__version__)).encode()).hexdigest()
    print(json.dumps(dict(seed=SEED,reuse=REUSE,trials=TRIALS,build=build,environment=env,
                          platform=platform.machine(),python=platform.python_version(),scipy=scipy_version,
                          numpy=np.__version__,matrices=MATRICES)))
    support={name:topology(arg.matrices,name) for name in MATRICES}
    for matrix,request,domain in CASES:
        case=case_from(*support[matrix],matrix,request,domain)
        print(json.dumps(measure(case,domain,engine,(build,env)),separators=(',',':')))


if __name__=='__main__':
    main()
