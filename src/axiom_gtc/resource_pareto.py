"""Joint resource admission and Pareto selection from measured held-out runs."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class Measurement:
    name:str
    latency_ns:float
    peak_bytes:int
    error:float
    joules:float|None=None
def select_pareto(records,*,max_error,max_bytes=None,max_joules=None):
    if type(records) not in (tuple,list) or not 1<=len(records)<=256 or not math.isfinite(max_error) or max_error<0 or max_bytes is not None and (type(max_bytes) is not int or max_bytes<1) or max_joules is not None and (not math.isfinite(max_joules) or max_joules<=0):raise ValueError('resource budget')
    use_energy=max_joules is not None
    good=[]
    for r in records:
        if type(r) is not Measurement or not isinstance(r.name,str) or not r.name or not math.isfinite(r.latency_ns) or r.latency_ns<=0 or type(r.peak_bytes) is not int or r.peak_bytes<1 or not math.isfinite(r.error) or r.error<0 or r.joules is not None and (not math.isfinite(r.joules) or r.joules<0):raise ValueError('measurement domain')
        if r.error<=max_error and (max_bytes is None or r.peak_bytes<=max_bytes) and (not use_energy or r.joules is not None and r.joules<=max_joules):good.append(r)
    if len({r.name for r in records})!=len(records):raise ValueError('duplicate route')
    def key(r):return (r.latency_ns,r.peak_bytes,r.error)+((r.joules,) if use_energy else ())
    def dominates(a,b):return all(x<=y for x,y in zip(key(a),key(b))) and any(x<y for x,y in zip(key(a),key(b)))
    front=tuple(sorted((b for b in good if not any(dominates(a,b) for a in good if a is not b)),key=lambda r:(key(r),r.name)))
    return front,{'energy_in_objective':use_energy,'rejected':len(records)-len(good),'selected':front[0].name if front else None}
