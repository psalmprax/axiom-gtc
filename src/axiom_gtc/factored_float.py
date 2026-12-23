"""Bounded floating factored activation algebra for attention and LayerNorm.

Exact real identities; floating roundoff and approximation are measured.
No dense hidden activation is constructed by these operations. The
attention score matrix is still dense and explicitly bounded.
"""
from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class FloatFactors:
    left:np.ndarray
    right:np.ndarray
    def __post_init__(self):
        a,b=self.left,self.right
        if type(a) is not np.ndarray or type(b) is not np.ndarray or a.dtype!=np.float64 or b.dtype!=np.float64 or a.ndim!=2 or b.ndim!=2 or not 1<=a.shape[0]<=1024 or not 1<=a.shape[1]<=128 or a.shape[1]!=b.shape[0] or not 1<=b.shape[1]<=4096 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('factor domain')
    @property
    def shape(self):return self.left.shape[0],self.right.shape[1]
    @property
    def bytes(self):return self.left.nbytes+self.right.nbytes
    def dense(self):return self.left@self.right
    def layernorm(self,gamma,beta,eps=1e-5):
        d=self.shape[1]
        if any(type(x) is not np.ndarray or x.dtype!=np.float64 or x.shape!=(d,) or not np.isfinite(x).all() for x in (gamma,beta)) or not np.isfinite(eps) or eps<=0:raise ValueError('layernorm domain')
        centered=self.right-self.right.mean(1,keepdims=True)
        gram=centered@centered.T/d
        var=np.einsum('ij,jk,ik->i',self.left,gram,self.left)
        # Negative variance from roundoff is only tolerated at numerical-noise scale.
        scale=np.maximum(1.,np.einsum('ij,jk,ik->i',np.abs(self.left),np.abs(gram),np.abs(self.left)))
        if np.any(var < -1e-12*scale) or not np.isfinite(var).all():raise ValueError('variance cancellation')
        a=self.left/np.sqrt(np.maximum(var,0)+eps)[:,None]
        b=centered*gamma[None,:]
        if np.any(beta):
            if a.shape[1]>=128:raise ValueError('rank budget')
            a=np.concatenate((a,np.ones((len(a),1))),axis=1);b=np.concatenate((b,beta[None,:]),axis=0)
        return FloatFactors(a,b)
def attention(q,k,v,*,causal=True,scale=None):
    if any(type(a) is not FloatFactors for a in (q,k,v)) or q.shape[1]!=k.shape[1] or k.shape[0]!=v.shape[0] or q.shape[0]*k.shape[0]>1048576 or type(causal) is not bool:raise ValueError('attention domain')
    if causal and q.shape[0]!=k.shape[0]:raise ValueError('causal alignment')
    scale=1/np.sqrt(q.shape[1]) if scale is None else scale
    if not np.isfinite(scale) or scale<=0:raise ValueError('attention scale')
    scores=(q.left@(q.right@k.right.T))@k.left.T*scale
    if not np.isfinite(scores).all():raise ValueError('nonfinite scores')
    if causal:scores[np.triu_indices(len(scores),1)]=-np.inf
    scores-=scores.max(1,keepdims=True);p=np.exp(scores);p/=p.sum(1,keepdims=True)
    return FloatFactors(p@v.left,v.right)
