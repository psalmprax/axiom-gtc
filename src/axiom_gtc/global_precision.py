"""Global discrete precision allocation under an additive measured-error budget."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Choice:
    name:str
    bytes:int
    error_units:int

def allocate_precision(groups,budget):
    """Exact bounded multiple-choice knapsack; minimize bytes, then error.

    Error units must be supplied by the caller (e.g. conservative propagated
    bounds or measured proxy). Additivity is not assumed to be a model guarantee.
    """
    if type(groups) not in (tuple,list) or not 1<=len(groups)<=256 or type(budget) is not int or not 0<=budget<=4096:raise ValueError('allocation budget')
    if any(type(g) not in (tuple,list) or not 1<=len(g)<=8 or any(type(c) is not Choice or type(c.name) is not str or not c.name or type(c.bytes) is not int or not 0<=c.bytes<=2**40 or type(c.error_units) is not int or not 0<=c.error_units<=4096 for c in g) for g in groups):raise ValueError('invalid choices')
    states={0:(0,())}
    for group in groups:
        nxt={}
        for e,(size,route) in states.items():
            for i,c in enumerate(group):
                v=e+c.error_units
                if v>budget:continue
                candidate=(size+c.bytes,route+(i,))
                if v not in nxt or candidate<nxt[v]:nxt[v]=candidate
        if not nxt:raise ValueError('no feasible global precision assignment')
        states=nxt
    e,(size,route)=min(states.items(),key=lambda z:(z[1][0],z[0],z[1][1]))
    return tuple(g[i] for g,i in zip(groups,route)),{'bytes':size,'error_units':e,'budget':budget}
