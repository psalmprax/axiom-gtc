import json
from time import perf_counter
from dataclasses import asdict
import numpy as np
from axiom_gtc.packed_network import select
from axiom_gtc.optimal_resolution import optimize
from axiom_gtc.resolution import plan

def matrix_study():
    shapes=((4096,1024),(1024,4096),(8192,1024))
    rng=np.random.default_rng(815)
    w=tuple(rng.standard_normal(s,dtype=np.float32)/np.float32(s[1]**.5) for s in shapes)
    def batches(seed):
        g=np.random.default_rng(seed)
        return {'normal':(g.standard_normal((32,1024),dtype=np.float32),g.integers(8192,size=32)),
                'uniform':(g.uniform(-1.5,1.5,(32,1024)).astype('f'),g.integers(8192,size=32))}
    start=perf_counter()
    k,r=select(w,batches(333),batches(725))
    return dict(shape=shapes,synthetic=True,selection_seconds=perf_counter()-start,status=r['status'],
                dense_bytes=sum(a.nbytes for a in w),
                records=[dict(**asdict(e),ratio=float(np.median(np.asarray(e.dense_ms)/e.candidate_ms)),
                              passed=e.passes(sum(a.nbytes for a in w)-1)) for e in r['records']])
def design_study():
    results=[]
    for seed in range(5):
        g=np.random.default_rng(seed)
        c=g.normal(size=(28,3)); m=np.rint(8*g.normal(size=(9,3))@c.T).astype(int)
        lo=m-g.integers(0,3,size=m.shape); hi=m+g.integers(0,3,size=m.shape)
        z=np.rint(c[:,2]*100).astype(int); t=np.c_[z-1,z+2]
        p=g.integers(1,8,len(lo)).tolist()
        items={}
        for name,f in (('heuristic',plan),('exact',optimize)):
            start=perf_counter(); r=f(lo,hi,p,t,depth=4,budget=75000)
            items[name]=dict(seconds=perf_counter()-start,**{k:v for k,v in r.items() if k!='policy'})
        results.append(dict(seed=seed,**items))
    return results
if __name__=='__main__':
    print(json.dumps(dict(network=matrix_study(),design=design_study()),indent=2))
