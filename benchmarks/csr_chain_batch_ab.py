"""Prepared chain batch A/B, including SciPy sparse-dense block multiplication."""
from csr_chain_plan_ab import *

def batch_bind(path):
    lib=C.CDLL(str(Path(path).resolve()));fn=lib.gtc_csr_chain_plan_execute_batch
    fn.argtypes=[H,PI,SZ,SZ,C.c_uint64,PI,SZ];fn.restype=C.c_int
    return fn

def run_batch(path):
    require_scipy()
    _,create,execute,free=plan_bind(path);batch=batch_bind(path)
    cases=[(str(n),p,[n]*(depth+1)) for n,p,depth in CASES]+[('rectangular',3,[32,128,64,256,16]),('wide',0.001,[10000]*3),('dense-row',20,[128]*4),('holdout-wide',0.02,[4096]*4),('holdout-rect',12,[96,256,32,128])]
    records=[]
    for case,p,dims in cases:
        mats,vector=fixture(dims,p,72831+sum(dims));data,args=descriptors(dims,mats)
        work=args[-1]; h=H();payload=SZ();assert create(*args,C.byref(h),C.byref(payload))==0
        sm=[csr_matrix((np.array(v,dtype=np.int64),np.array(ci,dtype=np.int32),np.array(rp,dtype=np.int32)),shape=(m,n)) for m,n,(rp,ci,v,_) in zip(dims,dims[1:],data)]
        try:
            for lanes in (4,16):
                rng=random.Random(43789+sum(dims)+lanes)
                vs=[vector]+[[rng.choice((-2,-1,0,1,2)) for _ in range(dims[-1])] for _ in range(lanes-1)]
                bound=max(abs(x) for v in vs for x in v)
                for a in reversed(mats):
                    counts={}
                    for (i,j),v in a:counts[i]=counts.get(i,0)+1
                    bound*=max(counts.values(),default=0)*max((abs(v) for _,v in a),default=0)
                    assert bound<2**63
                expected=[oracle(dims,mats,v) for v in vs]
                x=np.ascontiguousarray(np.array(vs,dtype=np.int64).T); xx=(I64*x.size)(*x.ravel());out=(I64*(dims[0]*lanes))()
                singles=[(I64*len(v))(*v) for v in vs];ys=[(I64*dims[0])() for _ in vs]
                def sequential():
                    for a,b in zip(singles,ys):assert execute(h,a,len(a),work,b,len(b))==0
                    return ys
                def batched():
                    assert batch(h,xx,lanes,len(xx),work*lanes,out,len(out))==0
                    return out
                def scipy_block():
                    y=x
                    for a in reversed(sm):y=a@y
                    return y
                funcs={'single':sequential,'batch':batched,'scipy_block':scipy_block}
                def verify(name,result):
                    actual=[list(v) for v in result] if name=='single' else np.asarray(result).reshape(dims[0],lanes).T.tolist()
                    assert actual==expected,(case,lanes,name)
                for name,fn in funcs.items():verify(name,fn())
                loops=30 if max(dims)<=256 else 10
                times={name:[] for name in funcs};digest=hashlib.sha256(repr(expected).encode()).hexdigest()
                for rep in range(7):
                    for name in (list(funcs) if rep%2==0 else list(reversed(funcs))):
                        fn=funcs[name];t=time.perf_counter_ns()
                        for _ in range(loops):result=fn()
                        elapsed=(time.perf_counter_ns()-t)/loops;verify(name,result);times[name].append(elapsed)
                        records.append(dict(case=case,density=p,depth=len(dims)-1,vectors=lanes,method=name,repeat=rep,loops=loops,ns_per_batch=elapsed,digest=digest))
                print(case,p,lanes,[(name,round(statistics.median(v)/1000,3)) for name,v in times.items()],flush=True)
        finally:free(h)
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library');p.add_argument('--output',default='csr-chain-batch-ab.csv');args=p.parse_args()
    records=run_batch(args.library)
    with open(args.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
