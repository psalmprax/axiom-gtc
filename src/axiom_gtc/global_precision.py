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

def choose_mixed_plans(layers,*,error_quantum,budget,tolerances=(.005,.02,.05)):
    """Generate actual MixedLinear candidates, then select globally by measured proxy.

    Each layer is (weight, calibration, admission). Sum of worst local output
    errors is only a proxy, not a propagated bound or a model-accuracy claim.
    """
    import math,torch
    from .mixed_precision import MixedLinear
    if type(layers) not in (list,tuple) or not 1<=len(layers)<=64 or not math.isfinite(error_quantum) or error_quantum<=0 or type(tolerances) not in (list,tuple) or not 1<=len(tolerances)<=6 or any(not math.isfinite(t) or t<0 for t in tolerances):raise ValueError('mixed precision allocation contract')
    groups=[];allplans=[]
    for w,a,b in layers:
        # Validate using the existing plan constructor, including calibration bounds.
        p=MixedLinear(w,a,b,atol=0.,rtol=0.)
        dense=MixedLinear.__new__(MixedLinear);dense.o,dense.n=w.shape;dense._dense=w.clone();dense.parts=[];dense._precision=p._precision;dense.storage_bytes=w.numel()*4;dense.counts={32:dense.o}
        choices=[Choice('dense',dense.storage_bytes,0)];plans={'dense':dense};ya,yb=a@w.T,b@w.T
        for i,t in enumerate(tolerances):
            p=MixedLinear(w,a,b,atol=t,rtol=0.)
            err=max(float((p.apply(a)-ya).abs().max()),float((p.apply(b)-yb).abs().max()))
            if not math.isfinite(err):continue
            u=math.ceil(err/error_quantum)
            if u>4096:continue
            key=f'mixed-{i}';choices.append(Choice(key,p.storage_bytes,u));plans[key]=p
        groups.append(tuple(choices));allplans.append(plans)
    selected,report=allocate_precision(groups,budget)
    return tuple(p[c.name] for p,c in zip(allplans,selected)),{**report,'routes':tuple(c.name for c in selected),'error_quantum':error_quantum,'error_is_local_proxy':True}
