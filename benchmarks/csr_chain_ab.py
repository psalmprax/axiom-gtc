"""Compare a right-associated chain-vector action with successive CSR products."""
import argparse
import ctypes as C
import csv
import hashlib
import random
import statistics
import time
from pathlib import Path

U32=C.c_uint32; I64=C.c_int64; SZ=C.c_size_t
PU=C.POINTER(U32); PI=C.POINTER(I64); PS=C.POINTER(SZ)
CASES=((64,1,8),(64,10,4),(256,1,4),(256,5,4),(512,1,8),(1024,0.5,4),(2048,0,4))


def bind(path):
    lib=C.CDLL(str(Path(path).resolve()))
    f=lib.gtc_csr_matmul_i64
    f.argtypes=[SZ,SZ,SZ,PU,PU,PI,SZ,PU,PU,PI,SZ,C.c_uint64,SZ,PU,PU,PI,SZ,PS];f.restype=C.c_int
    g=lib.gtc_csr_chain_apply_i64
    g.argtypes=[SZ,PS,C.POINTER(PU),C.POINTER(PU),C.POINTER(PI),PS,PI,SZ,C.c_uint64,PI,SZ];g.restype=C.c_int
    return f,g


def fixture(dims,p,seed):
    rng=random.Random(seed)
    mats=[]
    for m,n in zip(dims,dims[1:]):
        indices=sorted(rng.sample(range(m*n),int(m*n*p//100)))
        mats.append([(divmod(i,n),rng.choice((-3,-2,-1,1,2,3))) for i in indices])
    return mats,[rng.choice((-2,-1,0,1,2)) for _ in range(dims[-1])]


def csr(m,a):
    rows=[0]*(m+1);cols=[];vals=[]
    for (i,j),v in a:rows[i+1]+=1;cols.append(j);vals.append(v)
    for i in range(m):rows[i+1]+=rows[i]
    return (U32*len(rows))(*rows),(U32*len(cols))(*cols),(I64*len(vals))(*vals),len(vals)


def oracle(dims,mats,vector):
    x=list(vector)
    for i in reversed(range(len(mats))):
        y=[0]*dims[i]
        for (r,c),v in mats[i]:y[r]+=v*x[c]
        x=y
    return x


def prepare(dims,mats,vector,f,g):
    length=len(mats);width=max(dims); data=[csr(m,a) for m,a in zip(dims,mats)]
    initial=csr(dims[-1],[((i,0),v) for i,v in enumerate(vector) if v])
    rows=(PU*length)(*(a[0] for a in data));cols=(PU*length)(*(a[1] for a in data))
    vals=(PI*length)(*(a[2] for a in data));counts=(SZ*length)(*(a[3] for a in data))
    shape=(SZ*len(dims))(*dims); x=(I64*len(vector))(*vector)
    output=(I64*dims[0])();baseline_out=(I64*dims[0])()
    buffers=[((U32*(width+1))(),(U32*width)(),(I64*width)()) for _ in range(2)]
    count=SZ();work=sum(a[3] for a in data)
    def baseline():
        vr,vc,vv,nnz=initial
        for i in reversed(range(length)):
            rr,rc,rv=buffers[(length-1-i)%2]
            status=f(dims[i],dims[i+1],1,*data[i],vr,vc,vv,nnz,10000000,dims[i],rr,rc,rv,dims[i],C.byref(count))
            if status:raise ValueError(('baseline',status))
            vr,vc,vv,nnz=rr,rc,rv,count.value
        for i in range(dims[0]):baseline_out[i]=vv[vr[i]] if vr[i]<vr[i+1] else 0
        return baseline_out
    def candidate():
        status=g(length,shape,rows,cols,vals,counts,x,len(vector),work,output,dims[0])
        if status:raise ValueError(('candidate',status))
        return output
    return baseline,candidate


def run(path):
    f,g=bind(path);records=[]
    cases=[(str(n),p,[n]*(depth+1)) for n,p,depth in CASES]+[('rectangular',3,[32,128,64,256,16])]
    for case,p,dims in cases:
        mats,vector=fixture(dims,p,72831+sum(dims)); expected=oracle(dims,mats,vector)
        assert max(map(abs,expected),default=0)<2**63
        digest=hashlib.sha256(repr(expected).encode()).hexdigest()
        funcs=dict(zip(('sequential_csr','native_chain'),prepare(dims,mats,vector,f,g)))
        for fn in funcs.values():assert list(fn())==expected
        loops=50 if max(dims)<=256 else 20
        times={name:[] for name in funcs}
        for repeat in range(9):
            for name in (list(funcs) if repeat%2==0 else list(reversed(funcs))):
                fn=funcs[name];t=time.perf_counter_ns()
                for _ in range(loops):result=fn()
                elapsed=(time.perf_counter_ns()-t)/loops
                assert list(result)==expected
                times[name].append(elapsed)
                records.append(dict(case=case,density=p,depth=len(dims)-1,method=name,repeat=repeat,loops=loops,ns_per_call=elapsed,digest=digest))
        a,b=[statistics.median(v)/1000 for v in times.values()]
        print(case,p,len(dims)-1,round(a,3),round(b,3),round(a/b,3),flush=True)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library');p.add_argument('--output',default='csr-chain-ab.csv');args=p.parse_args()
    records=run(args.library)
    with open(args.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
