"""Adaptive exact sparse/dense matrix and approximate low-rank tensor portfolio."""
import numpy as np
from dataclasses import dataclass
class HybridMatrix:
    def __init__(self,w,*,density=.15):
        if type(w) is not np.ndarray or w.dtype!=np.int16 or w.ndim!=2 or not 1<=w.size<=1000000 or max(w.shape)>4096 or not 0<=density<=1:raise ValueError('hybrid matrix')
        self.o,self.n=w.shape;self.blocks=[];self.storage_bytes=0
        # Independently choose contiguous output-row tiles; sparse entries use
        # uint16 columns and int16 values. Accumulate in int64.
        for i in range(0,self.o,32):
            a=w[i:i+32];nnz=np.count_nonzero(a)
            if nnz<=density*a.size and nnz*4+(len(a)+1)*4<a.nbytes:
                rr,cc=np.nonzero(a);ptr=np.concatenate(([0],np.cumsum(np.bincount(rr,minlength=len(a))))).astype(np.int32);cols=cc.astype(np.uint16);vals=a[rr,cc].copy()
                self.blocks.append(('sparse',ptr,cols,vals));self.storage_bytes+=ptr.nbytes+cols.nbytes+vals.nbytes
            else:
                d=a.copy();self.blocks.append(('dense',d));self.storage_bytes+=d.nbytes
    def apply(self,x):
        if type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.n or not 1<=len(x)<=256 or len(x)*self.n*self.o>100000000:raise ValueError('hybrid input')
        xx=x.astype(np.int64);out=[]
        for b in self.blocks:
            if b[0]=='dense':out.append(xx@b[1].astype(np.int64).T)
            else:
                _,p,c,v=b;z=np.zeros((len(x),len(p)-1),np.int64)
                for i,(a,e) in enumerate(zip(p,p[1:])):z[:,i]=(xx[:,c[a:e]]*v[a:e].astype(np.int64)).sum(1)
                out.append(z)
        return np.concatenate(out,axis=1)

@dataclass(frozen=True)
class LowRankRoute:
    left:np.ndarray
    right:np.ndarray
    relative_frobenius:float
    def reconstruct(self):return self.left@self.right
    @property
    def bytes(self):return self.left.nbytes+self.right.nbytes

def discover_lowrank(w,*,max_rank=64,relative_tolerance=.01):
    """Select smallest measured SVD rank satisfying a reconstruction tolerance.
    Floating point reconstruction error is measured, not interval-certified.
    """
    if type(w) is not np.ndarray or w.dtype!=np.float64 or w.ndim!=2 or not 1<=w.size<=262144 or max(w.shape)>1024 or not np.isfinite(w).all() or type(max_rank) is not int or not 1<=max_rank<=128 or not np.isfinite(relative_tolerance) or not 0<=relative_tolerance<=1:raise ValueError('rank search budget')
    u,s,v=np.linalg.svd(w,full_matrices=False);den=np.linalg.norm(w)
    for k in range(1,min(max_rank,len(s))+1):
        a=u[:,:k]*s[:k];b=v[:k];err=float(np.linalg.norm(w-a@b)/den) if den else 0.
        if err<=relative_tolerance and a.nbytes+b.nbytes<w.nbytes:return LowRankRoute(a.copy(),b.copy(),err)
    return None
