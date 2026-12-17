"""Shared input dictionaries across sequential nonlinear layers.

For same-width matrices learn a common right factor from a stacked SVD.
Each individual layer retains its own left factor, and its residual is
reported independently. Nonlinear operations are not commuted with factors.
"""
from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class SharedDictionary:
    basis:np.ndarray
    factors:tuple
    residual_linf_operator:tuple
    def reconstruct(self,i):return self.factors[i]@self.basis
    @property
    def bytes(self):return self.basis.nbytes+sum(a.nbytes for a in self.factors)
def discover_shared(weights,*,max_rank=64,max_error=.01):
    if type(weights) not in (tuple,list) or not 2<=len(weights)<=32 or any(type(w) is not np.ndarray or w.dtype!=np.float64 or w.ndim!=2 or not w.size or max(w.shape)>512 or not np.isfinite(w).all() for w in weights) or any(w.shape[1]!=weights[0].shape[1] for w in weights) or sum(w.size for w in weights)>500000 or type(max_rank) is not int or not 1<=max_rank<=128 or not np.isfinite(max_error) or max_error<0:raise ValueError('dictionary budget')
    stack=np.concatenate(weights);_,_,v=np.linalg.svd(stack,full_matrices=False)
    for k in range(1,min(max_rank,len(v))+1):
        basis=v[:k].copy();factors=tuple(w@basis.T for w in weights)
        errors=tuple(float(np.abs(w-a@basis).sum(1).max()) for w,a in zip(weights,factors))
        p=SharedDictionary(basis,factors,errors)
        if max(errors)<=max_error and p.bytes<sum(w.nbytes for w in weights):return p
    return None
def apply_chain(plan,x):
    if type(plan) is not SharedDictionary or type(x) is not np.ndarray or x.dtype!=np.float64 or x.ndim!=2 or x.shape[1]!=plan.basis.shape[1] or len(x)>256 or not np.isfinite(x).all():raise ValueError('chain input')
    if any(w.shape[0]!=plan.basis.shape[1] for w in plan.factors[:-1]):raise ValueError('sequential shape')
    for i,w in enumerate(plan.factors):
        x=(x@plan.basis.T)@w.T
        if i+1<len(plan.factors):x=np.maximum(x,0)
    return x
