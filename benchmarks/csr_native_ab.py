"""Direct C ABI CSR comparison, no Python sparse object conversions.

Pass two shared libraries with the ABI-10 CSR symbol. See SPARSE_BENCHMARK.md
for the isolated kernel harness used for the recorded measurements.
"""
import ctypes as C
import random
import time
import statistics
import json
import hashlib
import argparse
from pathlib import Path

U32=C.c_uint32
I64=C.c_int64
SZ=C.c_size_t


def native(path):
    lib=C.CDLL(str(Path(path).resolve()))
    f=lib.gtc_csr_matmul_i64
    f.argtypes=[SZ,SZ,SZ,C.POINTER(U32),C.POINTER(U32),C.POINTER(I64),SZ,
                C.POINTER(U32),C.POINTER(U32),C.POINTER(I64),SZ,C.c_uint64,SZ,
                C.POINTER(U32),C.POINTER(U32),C.POINTER(I64),SZ,C.POINTER(SZ)]
    f.restype=C.c_int
    return f


def fixture(n,p,seed=817203):
    rng=random.Random(seed+100*n+p)
    def mat():
        indices=sorted(rng.sample(range(n*n),int(n*n*p//100)))
        return [(divmod(i,n),rng.choice((-7,-3,-1,1,3,7))) for i in indices]
    return mat(),mat()


def csr(m,a):
    rows=[0]*(m+1); cols=[]; vals=[]
    for (i,j),v in a:
        rows[i+1]+=1; cols.append(j); vals.append(v)
    for i in range(m): rows[i+1]+=rows[i]
    return (U32*len(rows))(*rows),(U32*len(cols))(*cols),(I64*len(vals))(*vals),len(vals)


def run(baseline,candidate):
    fns={'baseline':native(baseline),'candidate':native(candidate)}
    records=[]
    for n,p in [(64,1),(64,10),(128,3),(256,1),(256,5),(512,1),(1024,0.5),(2048,0)]:
        a,b=fixture(n,p); lookup={}; out={}
        for (k,j),v in b:lookup.setdefault(k,[]).append((j,v))
        for (i,k),v in a:
            for j,w in lookup.get(k,[]):out[i,j]=out.get((i,j),0)+v*w
        expected=sorted((ix,v) for ix,v in out.items() if v)
        if len(expected)>100000: raise ValueError('fixture exceeds output ceiling')
        ca,cb=csr(n,a),csr(n,b)
        cap=min(n*n,100000)
        rr=(U32*(n+1))();rc=(U32*cap)();rv=(I64*cap)();cnt=SZ()
        args=(n,n,n,*ca,*cb,10000000,cap,rr,rc,rv,cap,C.byref(cnt))
        def verify():
            assert cnt.value==len(expected)
            assert [((i,rc[j]),rv[j]) for i in range(n) for j in range(rr[i],rr[i+1])]==expected
        for f in fns.values():
            assert f(*args)==0
            verify()
        loops=100 if n<512 else 20
        times={name:[] for name in fns}
        for repeat in range(9):
            for name in (list(fns) if repeat%2==0 else list(reversed(fns))):
                f=fns[name];t=time.perf_counter_ns()
                for _ in range(loops):assert f(*args)==0
                elapsed=(time.perf_counter_ns()-t)/loops
                verify()
                times[name].append(elapsed)
                records.append(dict(n=n,p=p,method=name,repeat=repeat,loops=loops,
                                    ns_per_call=elapsed,digest=hashlib.sha256(repr(expected).encode()).hexdigest()))
        x,y=[statistics.median(times[name])/1000 for name in fns]
        print(n,p,len(expected),round(x,3),round(y,3),round(x/y,3),flush=True)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline');p.add_argument('candidate');p.add_argument('--output',default='csr-native-ab.json')
    args=p.parse_args()
    Path(args.output).write_text(json.dumps(run(args.baseline,args.candidate),indent=2))
