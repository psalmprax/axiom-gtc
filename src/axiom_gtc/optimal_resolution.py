"""Finite-world minimax cost with explicit completion and independent replay.

Persistent nuisance variables belong in the world ID, not as fresh independent
noise per action. Conditional independence is assumed only inside each world.
"""
from functools import lru_cache
import numpy as np
from .resolution import _problem, _range, diameter_floor, replay
from .hierarchical_design import members, overlaps


def optimize(lower,upper,prices,targets,*,depth=4,tolerance=None,budget=100000):
    lo,hi,t=_problem(lower,upper,prices,targets,depth)
    if type(budget) is not int or budget<1:
        raise ValueError('invalid budget')
    floor=diameter_floor(lo,hi,t)
    if tolerance is None:
        tolerance=floor['diameter']
    if type(tolerance) is not int or tolerance<0:
        raise ValueError('invalid tolerance')
    out=dict(floor=floor,tolerance=tolerance,visits=0,policy=None,optimal=False)
    if tolerance<floor['diameter']:
        return dict(out,status='impossible_in_box_model',optimal=True)
    @lru_cache(maxsize=16384)
    def span(mask):
        a,b=_range(t,list(members(mask)))
        return b-a
    @lru_cache(maxsize=8192)
    def solve(mask,left):
        # cost, policy, fully solved (None cost means no known feasible route).
        if span(mask)<=tolerance:
            return 0,None,True
        if not left:
            return None,None,True
        states=list(members(mask))
        choices={}
        complete=True
        for j,price in sorted(enumerate(prices),key=lambda p:p[1]):
            if out['visits']>=budget:
                complete=False
                break
            out['visits']+=1
            children=tuple(sorted(s for s in set(overlaps(lo[j],hi[j],states)) if span(s)>tolerance))
            if mask in children:
                continue
            # Equivalent maximal unresolved groups imply the same worst cost.
            choices.setdefault(children,(price,j))
            if not children:
                # A cheaper option cannot have been skipped; zero suffix cost.
                break
        best=None
        node=None
        for children,(price,j) in sorted(choices.items(),key=lambda z:(z[1][0],len(z[0]),z[1][1])):
            if best is not None and price>=best:
                continue
            worst=0
            branches=[]
            possible=True
            for child in sorted(children,key=lambda x:(-span(x),-x.bit_count())):
                c,p,done=solve(child,left-1)
                if c is None:
                    if not done: complete=False
                    possible=False
                    break
                if not done: complete=False
                worst=max(worst,c)
                branches.append(dict(mask=child,policy=p))
            if possible and (best is None or price+worst<best):
                best,node=price+worst,dict(action=j,branches=branches)
        return best,node,complete
    cost,node,done=solve((1<<len(t))-1,depth)
    out.update(policy=node,optimal=done)
    if cost is None:
        return dict(out,status='infeasible_at_depth' if done else 'unresolved')
    check=replay(lo,hi,prices,t,node,depth=depth,tolerance=tolerance)
    if check['cost']!=cost:
        raise ArithmeticError('minimax and independent replay disagree')
    return dict(out,status='feasible',checked=check)


def shared_offset(predictions,offsets,radii,targets):
    """Expand a finite persistent offset into world IDs with residual error.

    Values are integer ticks. The offset is exact per finite world; a grid
    alone is not a continuous calibration certificate.
    """
    p=np.asarray(predictions)
    t=np.asarray(targets)
    if (p.ndim!=2 or not p.size or p.dtype.kind not in 'iu' or
        any(type(v) is not int for v in offsets) or not offsets or
        len(radii)!=len(p) or any(type(v) is not int or v<0 for v in radii)
        or t.shape!=(p.shape[1],2) or t.dtype.kind not in 'iu'
        or p.shape[1]*len(offsets)>1024):
        raise ValueError('invalid shared offset grid')
    vals=(p.astype(object)[:,:,None]+np.array(offsets,dtype=object)[None,None,:]).reshape(len(p),-1)
    r=np.asarray(radii,dtype=object)[:,None]
    lo,hi=vals-r,vals+r
    if lo.min() < -2**31 or hi.max()>=2**31:
        raise ValueError('ticks outside model')
    return lo.astype(np.int64),hi.astype(np.int64),np.repeat(t,len(offsets),axis=0)
