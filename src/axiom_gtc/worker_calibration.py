"""Offline bounded synthetic worker calibration for int16 sparse polynomials."""
from dataclasses import dataclass
import random,statistics,struct,time

SIZES=(128,192,256)
WORKERS=(1,2,3,4)

def _key(a,b):
    n,m=len(a)//6,len(b)//6
    if not n or not m:return None
    if n*m<16384:return None
    if n!=m or n not in SIZES:return None
    span=struct.unpack_from('<I',a,len(a)-6)[0]-struct.unpack_from('<I',a)[0]+struct.unpack_from('<I',b,len(b)-6)[0]-struct.unpack_from('<I',b)[0]+1
    return n,'clustered' if span<=2*n*m else 'spread'

@dataclass(frozen=True)
class SparseWorkerProfile:
    entries:tuple
    def __post_init__(self):
        if type(self.entries) is not tuple:raise TypeError('immutable profile required')
        seen=set()
        for entry in self.entries:
            if type(entry) is not tuple or len(entry)!=3:raise ValueError('invalid profile entry')
            n,f,w=entry
            if type(n) is not int or n not in SIZES or type(f) is not str or f not in ('clustered','spread') or type(w) is not int or w not in WORKERS or (n,f) in seen:raise ValueError('invalid profile entry')
            seen.add((n,f))
    def choose(self,a,b):
        if type(a) is not bytes or type(b) is not bytes or len(a)%6 or len(b)%6 or len(a)>1536 or len(b)>1536:raise ValueError('invalid packed polynomial shape')
        key=_key(a,b)
        return next((w for n,f,w in self.entries if (n,f)==key),1)

def calibrate_sparse_workers(workspace,*,seed=631,rounds=5):
    """Explicit host calibration with distinct validation samples.

    Calibrate synthetic equal-size 128/192/256-term workloads. Select
    worker count only when training and held-out medians beat one lane
    by >=10%. Unknown workload shapes use one lane. No online timing.
    Caller owns workspace and should run on an otherwise idle host.
    """
    if type(seed) is not int or type(rounds) is not int or not 3<=rounds<=9:raise ValueError('invalid calibration settings')
    r=random.Random(seed);entries=[];evidence=[]
    def sample(n,f):
        upper=n*2 if f=='clustered' else 10000000
        return tuple(workspace.prepare_polynomial([(i,r.choice((-32768,-1,1,32767))) for i in sorted(r.sample(range(upper),n))]) for _ in range(2))
    def measure(a,b):
        expected=workspace.multiply_polynomial(a,b,workers=1)
        times={w:[] for w in WORKERS}
        for w in WORKERS:
            if workspace.multiply_polynomial(a,b,workers=w)!=expected:raise ArithmeticError('worker mismatch')
        for _ in range(rounds):
            order=list(WORKERS);r.shuffle(order)
            for w in order:
                t=time.perf_counter_ns();z=workspace.multiply_polynomial(a,b,workers=w);times[w].append(time.perf_counter_ns()-t)
                if z!=expected:raise ArithmeticError('worker mismatch')
        return {w:statistics.median(v) for w,v in times.items()}
    for n in SIZES:
        for f in ('clustered','spread'):
            train=measure(*sample(n,f));held=measure(*sample(n,f));best=min(WORKERS,key=train.get)
            chosen=best if train[best]<=.9*train[1] and held[best]<=.9*held[1] else 1
            entries.append((n,f,chosen));evidence.append((n,f,chosen,tuple(train[w] for w in WORKERS),tuple(held[w] for w in WORKERS)))
    return SparseWorkerProfile(tuple(entries)),tuple(evidence)
