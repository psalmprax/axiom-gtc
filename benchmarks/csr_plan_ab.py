"""Repeated fixed-pattern CSR: compare unplanned and reusable plan native calls."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

U32=C.c_uint32; I64=C.c_int64; SZ=C.c_size_t
PU=C.POINTER(U32); PI=C.POINTER(I64); PS=C.POINTER(SZ); H=C.c_void_p
CASES=((64,1),(64,10),(128,3),(256,1),(256,5),(512,1),(1024,0.5),(2048,0))

def bindings(path):
    lib=C.CDLL(str(Path(path).resolve()))
    f=lib.gtc_csr_matmul_i64
    f.argtypes=[SZ,SZ,SZ,PU,PU,PI,SZ,PU,PU,PI,SZ,C.c_uint64,SZ,PU,PU,PI,SZ,PS];f.restype=C.c_int
    create=lib.gtc_csr_plan_create
    create.argtypes=[SZ,SZ,SZ,PU,PU,SZ,PU,PU,SZ,C.c_uint64,SZ,C.POINTER(H),PS,PS];create.restype=C.c_int
    execute=lib.gtc_csr_plan_execute
    execute.argtypes=[H,PI,SZ,PI,SZ,C.c_uint64,SZ,PU,PU,PI,SZ,PS];execute.restype=C.c_int
    free=lib.gtc_csr_plan_free;free.argtypes=[H];free.restype=None
    return f,create,execute,free

def fixture(n,p):
    rng=random.Random(817203+100*n+p)
    def mat():
        indices=sorted(rng.sample(range(n*n),int(n*n*p//100)))
        return [(divmod(i,n),rng.choice((-7,-3,-1,1,3,7))) for i in indices]
    return mat(),mat()

def csr(m,a):
    rows=[0]*(m+1);cols=[];vals=[]
    for (i,j),v in a:rows[i+1]+=1;cols.append(j);vals.append(v)
    for i in range(m):rows[i+1]+=rows[i]
    return (U32*len(rows))(*rows),(U32*len(cols))(*cols),(I64*len(vals))(*vals),len(vals)

def oracle(a,b):
    lookup={};out={}
    for (k,j),v in b:lookup.setdefault(k,[]).append((j,v))
    for (i,k),v in a:
        for j,w in lookup.get(k,[]):out[i,j]=out.get((i,j),0)+v*w
    return sorted((ix,v) for ix,v in out.items() if v)

def run(path):
    f,create,execute,free=bindings(path);records=[]
    for n,p in CASES:
        a,b=fixture(n,p);expected=oracle(a,b);ca,cb=csr(n,a),csr(n,b)
        cap=min(n*n,100000);rr=(U32*(n+1))();rc=(U32*cap)();rv=(I64*cap)();cnt=SZ()
        handle=H();symbolic=SZ();products=SZ()
        prepare=(n,n,n,ca[0],ca[1],ca[3],cb[0],cb[1],cb[3],1000000,cap,C.byref(handle),C.byref(symbolic),C.byref(products))
        build=[]
        for _ in range(9):
            t=time.perf_counter_ns();status=create(*prepare);elapsed=time.perf_counter_ns()-t
            assert status==0,(n,p,status)
            build.append(elapsed);free(handle)
        assert create(*prepare)==0
        args=(n,n,n,*ca,*cb,10000000,cap,rr,rc,rv,cap,C.byref(cnt))
        planned=(handle,ca[2],ca[3],cb[2],cb[3],10000000,cap,rr,rc,rv,cap,C.byref(cnt))
        funcs={'unplanned':(f,args),'planned':(execute,planned)}
        def verify():
            assert cnt.value==len(expected)
            assert [((i,rc[j]),rv[j]) for i in range(n) for j in range(rr[i],rr[i+1])]==expected
        try:
            for fn,params in funcs.values():assert fn(*params)==0;verify()
            loops=100 if n<512 else 20
            times={name:[] for name in funcs}
            for repeat in range(9):
                for name in (list(funcs) if repeat%2==0 else list(reversed(funcs))):
                    fn,params=funcs[name];t=time.perf_counter_ns()
                    for _ in range(loops):assert fn(*params)==0
                    elapsed=(time.perf_counter_ns()-t)/loops;verify()
                    times[name].append(elapsed)
                    records.append(dict(n=n,p=p,method=name,repeat=repeat,loops=loops,ns_per_call=elapsed,digest=hashlib.sha256(repr(expected).encode()).hexdigest()))
            for repeat,v in enumerate(build):records.append(dict(n=n,p=p,method='prepare',repeat=repeat,loops=1,ns_per_call=v,digest=hashlib.sha256(repr(expected).encode()).hexdigest()))
            x,y=[statistics.median(times[name])/1000 for name in funcs];z=statistics.median(build)/1000
            print(n,p,'nnz',symbolic.value,'products',products.value,'unplanned/planned/prepare us',round(x,3),round(y,3),round(z,3),'speedup',round(x/y,3),'break-even',round(z/(x-y),2) if x>y else None,flush=True)
        finally:free(handle)
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library');p.add_argument('--output',default='csr-plan-ab.json');args=p.parse_args()
    Path(args.output).write_text(json.dumps(run(args.library),indent=2))
