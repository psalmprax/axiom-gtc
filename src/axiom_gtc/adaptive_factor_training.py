"""Adaptive low-rank training and shared dictionaries across model groups."""
import torch
from torch import nn
class AdaptiveLinear(nn.Module):
    def __init__(self,n,o,rank):
        super().__init__()
        if any(type(x) is not int for x in (n,o,rank)) or not 1<=rank<=min(n,o)<=4096 or n*o>1000000:raise ValueError('factor training budget')
        self.left=nn.Parameter(torch.empty(o,rank));self.right=nn.Parameter(torch.empty(rank,n))
        nn.init.kaiming_uniform_(self.left,a=5**.5);nn.init.kaiming_uniform_(self.right,a=5**.5)
    def forward(self,x):return (x@self.right.T)@self.left.T
    def candidate(self,rank):
        """Create smaller factor model via thin QR/SVD; old optimizer invalid.
        Must be admitted using independent validation loss before replacement.
        """
        if type(rank) is not int or not 1<=rank<=self.right.shape[0]:raise ValueError('rank')
        with torch.no_grad():
            a,r=torch.linalg.qr(self.left,mode='reduced');b,s=torch.linalg.qr(self.right.T,mode='reduced')
            u,z,v=torch.linalg.svd(r@s.T,full_matrices=False)
            k=min(rank,len(z));p=AdaptiveLinear(self.right.shape[1],self.left.shape[0],k).to(self.left)
            p.left.copy_((a@u[:,:k])*z[:k].sqrt());p.right.copy_(z[:k,None].sqrt()*(v[:k]@b.T))
            return p,float(z[k:].norm())
def admit_rank(module,calibration,holdout,ranks,*,max_delta):
    import math
    if type(module) is not AdaptiveLinear or not math.isfinite(max_delta) or max_delta<0 or type(ranks) is not tuple or not 1<=len(ranks)<=16:raise ValueError('rank admission')
    x,y=calibration;u,v=holdout
    if torch.equal(x,u):raise ValueError('distinct validation inputs')
    def loss(m,a,b):
        z=m(a)
        if z.shape!=b.shape or not torch.isfinite(z).all() or not torch.isfinite(b).all():raise ValueError('validation domain')
        return float((z-b).square().mean())
    with torch.no_grad():
        a,b=loss(module,x,y),loss(module,u,v)
        for k in sorted(set(ranks)):
            p,e=module.candidate(k)
            da,db=loss(p,x,y)-a,loss(p,u,v)-b
            if max(da,db)<=max_delta:return p,dict(rank=k,calibration_delta=da,holdout_delta=db,factor_residual=e,optimizer_reset_required=True)
    return module,dict(rank=module.right.shape[0],optimizer_reset_required=False)
def grouped_dictionary(groups,*,max_rank=64,max_error=.01):
    """Fit one basis across multiple named model groups; retain group slices."""
    from .shared_dictionary import discover_shared
    if type(groups) is not dict or not 2<=len(groups)<=8 or any(type(k) is not str or not k or type(v) is not tuple or not v for k,v in groups.items()):raise ValueError('group contract')
    names=[];weights=[]
    for k in sorted(groups):
        names.extend((k,i) for i in range(len(groups[k])));weights.extend(groups[k])
    p=discover_shared(tuple(weights),max_rank=max_rank,max_error=max_error)
    return None if p is None else (p,tuple(names))
