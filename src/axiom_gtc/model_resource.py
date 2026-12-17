"""Joint measured prefill/decode, memory, quality and energy admission.

Only comparable receipts may be supplied. Energy is never inferred from
latency. Missing energy excludes a candidate if energy is constrained.
"""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class ModelReceipt:
    name:str
    identity:tuple
    prefill_ms:float
    decode_ms:float
    peak_bytes:int
    nll_delta:float
    top1:float
    joules:float|None=None
def select_model(records,*,max_nll_delta,min_top1,max_peak_bytes,max_joules=None):
    if type(records) is not tuple or not 1<=len(records)<=64 or not math.isfinite(max_nll_delta) or max_nll_delta<0 or not math.isfinite(min_top1) or not 0<=min_top1<=1 or type(max_peak_bytes) is not int or max_peak_bytes<=0 or max_joules is not None and (not math.isfinite(max_joules) or max_joules<=0):raise ValueError('model resource policy')
    if any(type(x) is not ModelReceipt or not x.name or type(x.identity) is not tuple or not x.identity or any(not math.isfinite(v) for v in (x.prefill_ms,x.decode_ms,x.nll_delta,x.top1)) or min(x.prefill_ms,x.decode_ms)<=0 or not 0<=x.top1<=1 or type(x.peak_bytes) is not int or x.peak_bytes<=0 or x.joules is not None and (not math.isfinite(x.joules) or x.joules<0) for x in records):raise ValueError('model evidence')
    if len({x.name for x in records})!=len(records) or any(x.identity!=records[0].identity for x in records):raise ValueError('unmatched evidence')
    admitted=[x for x in records if x.nll_delta<=max_nll_delta and x.top1>=min_top1 and x.peak_bytes<=max_peak_bytes and (max_joules is None or x.joules is not None and x.joules<=max_joules)]
    use_energy=max_joules is not None
    def objective(x):return (x.prefill_ms,x.decode_ms,x.peak_bytes,x.nll_delta,1-x.top1)+((x.joules,) if use_energy else ())
    def dominates(x,y):
        a,b=objective(x),objective(y)
        return all(i<=j for i,j in zip(a,b)) and any(i<j for i,j in zip(a,b))
    front=tuple(sorted((x for x in admitted if not any(dominates(y,x) for y in admitted if x is not y)),key=lambda x:(x.decode_ms,x.prefill_ms,x.peak_bytes,x.name)))
    return front,dict(admitted=tuple(x.name for x in admitted),rejected=tuple(x.name for x in records if x not in admitted),selected=front[0].name if front else None,energy_constrained=use_energy,energy_available=tuple(x.name for x in records if x.joules is not None),selection_policy='minimum decode latency on Pareto frontier')
