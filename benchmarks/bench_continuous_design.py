from time import perf_counter
import json
import numpy as np
from axiom_gtc.continuous_design import digitize
from axiom_gtc.optimal_resolution import optimize


def trial(seed,n):
    g=np.random.default_rng(seed)
    p=g.integers(-50,51,(7,n))
    p[0]=0
    targets=np.c_[np.arange(n),np.arange(n)]
    prices=[1,3,4,4,2,7,5]
    start=perf_counter()
    d=digitize(p-1,p+1,targets,bias=(-12,12),quantum=4)
    built=perf_counter()
    r=d.plan(prices,depth=4,budget=500000)
    finish=perf_counter()
    independent=optimize(-((2-(p-1)+12)//4),(p+1+12+2)//4,
                         prices,targets,depth=4,tolerance=0,budget=500000)
    samples=0
    if r['status']=='feasible':
        for i in range(n):
            for b in (-12.,-7.5,0.,1.5,11.75,12.):
                obs=np.floor((p[:,i]+b+g.uniform(-1,1,7)+2)/4).astype(int)
                l,h=d.decode(prices,r,lambda j:int(obs[j]),depth=4)['interval']
                if not l<=i<=h:raise ArithmeticError('lost source world')
                samples+=1
    return dict(seed=seed,n=n,worlds=len(d.targets),events=d.scanned,build_s=built-start,
                search_and_replay_s=finish-built,samples=samples,
                independent_floor=independent['floor']['diameter'],
                **{k:v for k,v in r.items() if k!='policy'})
if __name__=='__main__':
    print(json.dumps([trial(901+n,n) for n in (16,32,64,96)],indent=2))
