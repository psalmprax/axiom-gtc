"""Sparse exact affine quotient of deterministic Pauli-flow constraints."""
from collections import defaultdict
from heapq import heappush,heappop
from .r39_shared_flow import Trace,_xor,_sub,_mask,_bits

def _replace(lit,q,repl):
    if lit[0]&(1<<q):return _xor((lit[0]^(1<<q),lit[1]),repl)
    return lit

def _mapped(spec,q,repl):
    k,lits,p=spec
    return k,tuple(_replace(v,q,repl) for v in lits),p

def _verify(t,original,active,eliminated,remaining,output):
    # Reconstruct a parameterization of all original variables independently
    # by composing the eliminated affine equations in reverse order.
    repl={j:(1<<(i+1),0) for i,j in enumerate(remaining)}
    rank={}
    for idx,q,replacement in reversed(eliminated):
        if q in repl:return False
        repl[q]=_sub(replacement,repl)
        row=original[idx]
        if row[0]!="zero":return False
        mask=row[1][0][0]
        while mask:
            p=mask&-mask
            if p not in rank:rank[p]=mask;break
            mask^=rank[p]
    if set(repl)!=set(range(1,t.variables+1)) or len(rank)!=len(eliminated):return False
    if len(remaining)+len(eliminated)!=t.variables:return False
    if any(_sub(original[idx][1][0],repl)!=(0,0) for idx,q,rep in eliminated):return False
    expected=[(k,tuple(_sub(v,repl) for v in lits),p) for i,(k,lits,p) in enumerate(original) if i in active]
    return tuple(expected)==output.factors and output.variables==len(remaining)

def sparse_quotient(t,B,*,max_steps=4096):
    """Eliminate only exact affine equalities, never truncate a factor.

    Candidate pivots for short equations are selected by actual structural
    scope cost; every removed equation is verified in the final chart and
    its mask row must add an independent constraint.
    """
    original=tuple(t.factors)+tuple(("zero",(v,),None) for v in t.rows)
    active=dict(enumerate(original));by=defaultdict(set);queue=[];eliminated=[]
    def index(idx,spec,add):
        for j in _bits(_mask(spec[1])):
            if add:by[j].add(idx)
            else:by[j].remove(idx)
    def enqueue(idx):
        if idx in active and active[idx][0]=="zero":
            n=active[idx][1][0][0].bit_count()
            if 1<=n<=4:heappush(queue,(n,idx))
    for idx,spec in active.items():index(idx,spec,True);enqueue(idx)
    steps=0
    while queue and steps<max_steps:
        size,idx=heappop(queue);steps+=1
        if idx not in active:continue
        row=active[idx][1][0]
        if row[0].bit_count()!=size:continue
        options=[]
        for q in _bits(row[0]):
            affected=by[q]
            if size>2 and len(affected)>7:continue
            replacement=(row[0]^(1<<q),row[1]);growth=-(1<<size);width=0;ok=True
            for k in affected:
                if k==idx:continue
                old=active[k];new=_mapped(old,q,replacement)
                before=_mask(old[1]).bit_count();after=_mask(new[1]).bit_count()
                if size>2 and after>max(4,before):ok=False;break
                growth+=(1<<after)-(1<<before);width=max(width,after)
            if ok and (size<=2 or growth<=0):
                options.append((growth,width,len(affected),q,replacement))
        if not options:continue
        _,_,_,q,replacement=min(options);affected=tuple(by[q])
        for k in affected:
            spec=active[k];index(k,spec,False)
            if k==idx:del active[k];continue
            new=_mapped(spec,q,replacement);active[k]=new;index(k,new,True);enqueue(k)
        eliminated.append((idx,q,replacement))
        if by[q]:raise AssertionError("pivot still active")
    removed={q for _,q,_ in eliminated}
    remaining=tuple(j for j in range(1,t.variables+1) if j not in removed)
    # Surviving variables use contiguous coordinates, but preserve even
    # absent independent histories (their free sum is handled by graph).
    remap={j:(1<<(i+1),0) for i,j in enumerate(remaining)}
    output=Trace(len(remaining),t.branches,tuple((k,tuple(_sub(v,remap) for v in lits),p)
                 for _,(k,lits,p) in sorted(active.items())),())
    if not _verify(t,original,active,eliminated,remaining,output):raise AssertionError("sparse affine quotient certificate")
    return output,dict(variables_before=t.variables,variables_after=output.variables,
                       eliminated_constraints=len(eliminated),factor_count_before=len(original),
                       factor_count_after=len(output.factors),planning_steps=steps)
