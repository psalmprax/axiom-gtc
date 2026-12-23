"""Irregular interval sensors, with independent endpoint-policy replay."""
import json
from time import perf_counter
import numpy as np
from axiom_gtc.resolution import plan, infer


def run():
    output=[]
    for seed in range(5):
        g=np.random.default_rng(seed)
        centers=g.normal(size=(109,3))
        m=np.rint(8*g.normal(size=(14,3))@centers.T).astype(int)
        radius=g.integers(1,4,size=m.shape)
        lo,hi=m-radius,m+radius
        x=np.rint(centers[:,2]*100).astype(int)
        targets=np.c_[x-1,x+2]
        prices=g.integers(1,6,len(lo)).tolist()
        cases=[]
        for depth in (1,2,3,4,5,6):
            start=perf_counter()
            r=plan(lo,hi,prices,targets,depth=depth)
            duration=perf_counter()-start
            count=0
            if r['status']=='feasible':
                for i,value in enumerate(x):
                    a,b=infer(lo,hi,prices,targets,r,lambda j:int(lo[j,i]),depth=depth)['interval']
                    if not a<=value<=b:
                        raise ArithmeticError('target excluded')
                    count+=1
            cases.append(dict(depth=depth,seconds=duration,endpoint_samples=count,
                              **{k:v for k,v in r.items() if k!='policy'}))
        output.append(dict(seed=seed,states=len(x),sensors=len(lo),cases=cases))
    return output


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
