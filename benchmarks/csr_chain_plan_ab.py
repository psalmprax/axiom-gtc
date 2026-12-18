"""Prepared numeric chain A/B; changing vectors, identical right association."""
from csr_chain_ab import *
# The exact correctness validators (csr_chain_*_validate.py) reuse this
# module's ctypes bindings and oracle through star imports but never touch
# NumPy or SciPy; only the timing comparisons do. Keep the import optional so
# verify-local.sh can gate the validators on hosts without SciPy.
try:
    import numpy as np
    import scipy
    from scipy.sparse import csr_matrix
except ImportError as _scipy_missing:
    np=scipy=csr_matrix=None
    SCIPY_IMPORT_ERROR=_scipy_missing
else:
    SCIPY_IMPORT_ERROR=None


def require_scipy():
    """Fail clearly when a timing comparison runs without NumPy/SciPy."""
    if SCIPY_IMPORT_ERROR is not None:
        raise SystemExit(f'timing comparison requires NumPy and SciPy: {SCIPY_IMPORT_ERROR}')

H=C.c_void_p

def plan_bind(path):
    lib=C.CDLL(str(Path(path).resolve()))
    _,old=bind(path)
    create=lib.gtc_csr_chain_plan_create
    create.argtypes=[SZ,PS,C.POINTER(PU),C.POINTER(PU),C.POINTER(PI),PS,C.c_uint64,C.POINTER(H),PS]
    create.restype=C.c_int
    execute=lib.gtc_csr_chain_plan_execute
    execute.argtypes=[H,PI,SZ,C.c_uint64,PI,SZ];execute.restype=C.c_int
    free=lib.gtc_csr_chain_plan_free
    free.argtypes=[H];free.restype=None
    return old,create,execute,free


def descriptors(dims,mats):
    data=[csr(m,a) for m,a in zip(dims,mats)]
    length=len(data);work=sum(a[3] for a in data)
    shape=(SZ*len(dims))(*dims)
    rows=(PU*length)(*(a[0] for a in data));cols=(PU*length)(*(a[1] for a in data))
    vals=(PI*length)(*(a[2] for a in data));counts=(SZ*length)(*(a[3] for a in data))
    return data,(length,shape,rows,cols,vals,counts,work)


def run(path):
    require_scipy()
    old,create,execute,free=plan_bind(path)
    records=[]
    cases=[(str(n),p,[n]*(depth+1)) for n,p,depth in CASES]+[
        ('rectangular',3,[32,128,64,256,16]),('wide',0.001,[10000,10000,10000]),
        ('dense-row',20,[128,128,128,128]),('holdout-wide',0.02,[4096]*4),
        ('holdout-rect',12,[96,256,32,128])]
    for case,p,dims in cases:
        mats,vector=fixture(dims,p,72831+sum(dims))
        rng=random.Random(43789+sum(dims)); vectors=[vector]+[[rng.choice((-2,-1,0,1,2)) for _ in range(dims[-1])] for _ in range(3)]
        expected=[oracle(dims,mats,v) for v in vectors]
        # Prove int64 partial sums fit in both libraries, for all four inputs.
        for vector in vectors:
            bound=max(map(abs,vector),default=0)
            for a in reversed(mats):
                counts={}
                for (i,j),v in a:counts[i]=counts.get(i,0)+1
                bound*=max(counts.values(),default=0)*max((abs(v) for _,v in a),default=0)
                assert bound<2**63
        data,args=descriptors(dims,mats);work=args[-1]
        input_bytes=sum(4*(m+1)+12*len(a) for m,a in zip(dims,mats))
        xs=[(I64*len(v))(*v) for v in vectors]
        nx=[np.array(v,dtype=np.int64) for v in vectors]
        output=(I64*dims[0])();sm=[]
        for m,n,a in zip(dims,dims[1:],data):
            rp,ci,v,nnz=a
            sm.append(csr_matrix((np.array(v,dtype=np.int64),np.array(ci,dtype=np.int32),np.array(rp,dtype=np.int32)),shape=(m,n)))
        prepare=[]
        for _ in range(9):
            handle=H();payload=SZ();t=time.perf_counter_ns()
            assert create(*args,C.byref(handle),C.byref(payload))==0
            prepare.append(time.perf_counter_ns()-t);free(handle)
        handle=H();payload=SZ();assert create(*args,C.byref(handle),C.byref(payload))==0
        def unplanned(q):
            assert old(*args[:-1],xs[q],len(xs[q]),work,output,dims[0])==0
            return output
        def planned(q):
            assert execute(handle,xs[q],len(xs[q]),work,output,dims[0])==0
            return output
        def scipy_chain(q):
            y=nx[q]
            for a in reversed(sm):y=a@y
            return y
        funcs={'unplanned':unplanned,'prepared':planned,'scipy':scipy_chain}
        digest=hashlib.sha256(repr(expected).encode()).hexdigest()
        base=dict(case=case,density=p,depth=len(dims)-1,input_bytes=input_bytes,retained_payload=payload.value,digest=digest)
        try:
            for fn in funcs.values():
                for q in range(4):assert list(fn(q))==expected[q]
            loops=100 if max(dims)<=256 else 32
            times={name:[] for name in funcs}
            for repeat in range(9):
                for name in (list(funcs) if repeat%2==0 else list(reversed(funcs))):
                    fn=funcs[name];t=time.perf_counter_ns()
                    for i in range(loops):result=fn(i%4)
                    elapsed=(time.perf_counter_ns()-t)/loops
                    assert list(result)==expected[(loops-1)%4]
                    times[name].append(elapsed)
                    records.append(dict(**base,method=name,repeat=repeat,loops=loops,ns_per_call=elapsed))
            for r,t in enumerate(prepare):records.append(dict(**base,method='prepare',repeat=r,loops=1,ns_per_call=t))
            print(case,p,[(name,round(statistics.median(v)/1000,3)) for name,v in times.items()], 'prepare',round(statistics.median(prepare)/1000,3),'payload',payload.value,'/',input_bytes,flush=True)
        finally:free(handle)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library');p.add_argument('--output',default='csr-chain-plan-ab.csv');args=p.parse_args()
    records=run(args.library)
    with open(args.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    print('numpy',np.__version__,'scipy',scipy.__version__)
