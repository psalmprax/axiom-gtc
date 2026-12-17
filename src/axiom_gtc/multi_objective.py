"""Bounded multi-objective route selection; missing energy stays unknown."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class Evidence:
    name:str
    latency:float
    bytes:int
    error:float
    joules:float|None=None
def select_pareto(evidence,*,max_bytes,max_error,max_joules=None):
    if type(evidence) is not tuple or not 1<=len(evidence)<=128 or type(max_bytes) is not int or max_bytes<0 or not math.isfinite(max_error) or max_error<0 or max_joules is not None and (not math.isfinite(max_joules) or max_joules<0):raise ValueError('policy')
    if any(type(e) is not Evidence or not e.name or type(e.bytes) is not int or e.bytes<0 or any(not math.isfinite(x) or x<0 for x in (e.latency,e.error)) or e.joules is not None and (not math.isfinite(e.joules) or e.joules<0) for e in evidence) or len({e.name for e in evidence})!=len(evidence):raise ValueError('evidence')
    admitted=[e for e in evidence if e.bytes<=max_bytes and e.error<=max_error and (max_joules is None or e.joules is not None and e.joules<=max_joules)]
    if not admitted:return None,()
    def dominates(a,b):
        if (a.joules is None)!=(b.joules is None):return False
        x=(a.latency,a.bytes,a.error)+( () if a.joules is None else (a.joules,))
        y=(b.latency,b.bytes,b.error)+( () if b.joules is None else (b.joules,))
        return all(i<=j for i,j in zip(x,y)) and any(i<j for i,j in zip(x,y))
    front=tuple(sorted((e for e in admitted if not any(dominates(a,e) for a in admitted)),key=lambda e:(e.latency,e.bytes,e.error,e.name)))
    return front[0],front
