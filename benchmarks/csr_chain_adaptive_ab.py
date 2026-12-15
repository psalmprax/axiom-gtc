"""Matched isolated or full-native chain-vector A/B against SciPy int64 CSR."""
from csr_chain_ab import *
import numpy as np
import scipy
from scipy.sparse import csr_matrix


def run_comparison(old, new):
    libs={'old':bind(old),'adaptive':bind(new)}
    records=[]
    cases=[(str(n),p,[n]*(depth+1)) for n,p,depth in CASES]+[
        ('rectangular',3,[32,128,64,256,16]),
        ('wide',0.001,[10000,10000,10000]),
        ('dense-row',20,[128,128,128,128])]
    for case,p,dims in cases:
        mats,vector=fixture(dims,p,72831+sum(dims));expected=oracle(dims,mats,vector)
        # Bound every stage by the maximum row length times max coefficient
        # and max input magnitude. These fixtures fit int64, including partial sums.
        bound=max(map(abs,vector),default=0)
        for a in reversed(mats):
            counts={}
            for (i,j),v in a: counts[i]=counts.get(i,0)+1
            bound*=max(counts.values(),default=0)*max((abs(v) for _,v in a),default=0)
            assert bound<2**63
        funcs={name:prepare(dims,mats,vector,*lib)[1] for name,lib in libs.items()}
        sm=[]
        for m,n,a in zip(dims,dims[1:],mats):
            rp,ci,v,nnz=csr(m,a)
            sm.append(csr_matrix((np.array(v,dtype=np.int64),np.array(ci,dtype=np.int32),
                                  np.array(rp,dtype=np.int32)),shape=(m,n)))
        x=np.array(vector,dtype=np.int64)
        def scipy_chain():
            y=x
            for a in reversed(sm):y=a@y
            return y
        funcs['scipy']=scipy_chain
        for fn in funcs.values():assert list(fn())==expected
        loops=100 if max(dims)<=256 else 30
        times={name:[] for name in funcs}
        for repeat in range(9):
            for name in (list(funcs) if repeat%2==0 else list(reversed(funcs))):
                fn=funcs[name];t=time.perf_counter_ns()
                for _ in range(loops):result=fn()
                elapsed=(time.perf_counter_ns()-t)/loops
                assert list(result)==expected
                times[name].append(elapsed)
                records.append(dict(case=case,density=p,depth=len(dims)-1,method=name,
                                    repeat=repeat,loops=loops,ns_per_call=elapsed,
                                    digest=hashlib.sha256(repr(expected).encode()).hexdigest()))
        print(case,p,[(name,round(statistics.median(v)/1000,3)) for name,v in times.items()],flush=True)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('old');p.add_argument('new')
    p.add_argument('--output',default='csr-chain-adaptive-ab.csv')
    args=p.parse_args()
    records=run_comparison(args.old,args.new)
    with open(args.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(records)
    print('numpy',np.__version__,'scipy',scipy.__version__)
