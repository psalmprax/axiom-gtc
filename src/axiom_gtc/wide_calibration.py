"""Explicit host-specific wide product worker calibration."""
from dataclasses import dataclass
import random,statistics,time

def _key(p):
    if type(p.count) is not int or type(p.payload) is not bytes or not 1<=p.count<=4096 or not 1<=len(p.payload)<=2*1024**2:raise ValueError('calibration workload budget')
    return p.count,(len(p.payload)+16383)//16384

@dataclass(frozen=True)
class WideWorkerProfile:
    count:int
    byte_bucket:int
    workers:int
    def __post_init__(self):
        if any(type(x) is not int for x in (self.count,self.byte_bucket,self.workers)) or not 1<=self.count<=4096 or not 1<=self.byte_bucket<=128 or not 1<=self.workers<=4:raise ValueError('invalid wide worker profile')
    def choose(self,packed):
        try:key=_key(packed)
        except ValueError:return 1
        return self.workers if key==(self.count,self.byte_bucket) else 1

def calibrate_wide_workers(workspace,training,holdout,*,rounds=5,seed=631):
    """Use distinct caller-supplied workloads; no global or online timing."""
    key=_key(training)
    if _key(holdout)!=key or training.payload==holdout.payload:raise ValueError('require distinct matched calibration workloads')
    if type(rounds) is not int or not 3<=rounds<=9 or type(seed) is not int:raise ValueError('invalid calibration settings')
    rng=random.Random(seed)
    def measure(p):
        ref=workspace.product(p,adaptive=True,workers=1);samples=[[] for _ in range(4)]
        for w in range(1,5):
            if workspace.product(p,adaptive=True,workers=w)!=ref:raise ArithmeticError('wide worker mismatch')
        for _ in range(rounds):
            order=list(range(4));rng.shuffle(order)
            for i in order:
                t=time.perf_counter_ns();z=workspace.product(p,adaptive=True,workers=i+1);samples[i].append(time.perf_counter_ns()-t)
                if z!=ref:raise ArithmeticError('wide worker mismatch')
        return tuple(statistics.median(v) for v in samples)
    train,held=measure(training),measure(holdout);best=min(range(4),key=train.__getitem__)
    chosen=best+1 if train[best]<=.9*train[0] and held[best]<=.9*held[0] else 1
    return WideWorkerProfile(*key,chosen),(train,held)
