"""Containment of empirical mixed-precision risk at a complete network boundary."""
from dataclasses import dataclass
import numpy as np
from .half_decode import HalfDecode, _check_batches
from .guarded_projection import Evidence, quality


def _validate(weights):
    if (not 2<=len(weights)<=16 or any(not isinstance(w,np.ndarray) or w.ndim!=2
            or w.dtype!=np.float32 or not w.flags.c_contiguous or not w.size or
            not np.isfinite(w).all() for w in weights)
            or any(a.shape[0]!=b.shape[1] for a,b in zip(weights,weights[1:]))):
        raise ValueError('incompatible float32 network')


def dense(weights,x):
    for i,w in enumerate(weights):
        x=w@x
        if i<len(weights)-1:
            x=np.tanh(x)
    return x


@dataclass
class PackedNetwork:
    weights: tuple
    @property
    def nbytes(self):
        return sum(w.nbytes for w in self.weights)
    def __call__(self,x):
        for i,k in enumerate(self.weights):
            x=k(x)
            if i<len(self.weights)-1:
                x=np.tanh(x)
        return x


def select(weights,calibration,validation):
    """Admission at composed output, never independent layer pass aggregation."""
    from time import perf_counter_ns
    _validate(weights)
    _check_batches(weights[0],calibration,validation)
    limit=sum(w.nbytes for w in weights)-1
    try:
        packed=PackedNetwork(tuple(HalfDecode(w) for w in weights))
    except (RuntimeError,FileNotFoundError):
        return None,dict(status='unavailable',records=[])
    records=[]
    for phase,batches in (('calibration',calibration),('validation',validation)):
        for name,(xs,labels) in batches.items():
            timings=[[],[]];outputs=[[],[]]
            for i,x in enumerate(xs):
                for route in (i%2,1-i%2):
                    start=perf_counter_ns()
                    y=packed(x) if route else dense(weights,x)
                    timings[route].append((perf_counter_ns()-start)/1e6)
                    outputs[route].append(y)
            agreement,delta=quality(*outputs,labels)
            e=Evidence(('packed-network-v1',tuple(w.shape for w in weights)),phase+'/'+name,
                        *map(tuple,timings),agreement,delta,packed.nbytes)
            records.append(e)
    passed=all(r.passes(limit) for r in records)
    return packed if passed else None,dict(status='admitted' if passed else 'dense',records=records)
