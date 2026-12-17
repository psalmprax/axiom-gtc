"""Bounded certified integer rank factorization and device-native execution."""
from fractions import Fraction
from math import lcm


def discover_integer_factors(w, max_rank=16):
    """Return (C,B,denominator) with C@B == denominator*W, or None.

    Modular pivot search proposes a basis; rational solve and integer
    reconstruction certify it. A missed candidate is not a rank proof.
    """
    import numpy as np
    if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not w.size or w.size>4000000 or max(w.shape)>4096 or w.min() < -8 or w.max()>7 or type(max_rank) is not int or not 1<=max_rank<=16:
        raise ValueError('factor discovery budget')
    p=65521; r=w.astype(np.int64)%p; rows=[]; cols=[]
    for _ in range(max_rank):
        active=np.flatnonzero(r.any(axis=1))
        if not len(active):break
        i=int(active[0]);j=int(np.flatnonzero(r[i])[0]);rows.append(i);cols.append(j)
        f=r[:,j]*pow(int(r[i,j]),-1,p)%p
        r=(r-f[:,None]*r[i].copy())%p
    if r.any() or not rows:return None
    b=w[rows].copy();k=len(rows)
    a=[[Fraction(int(b[i,j])) for j in cols]+[Fraction(i==j) for j in range(k)] for i in range(k)]
    for i in range(k):
        pivot=next((j for j in range(i,k) if a[j][i]),None)
        if pivot is None:return None
        a[i],a[pivot]=a[pivot],a[i];v=a[i][i];a[i]=[x/v for x in a[i]]
        for j in range(k):
            if j!=i:
                v=a[j][i];a[j]=[x-v*y for x,y in zip(a[j],a[i])]
    inv=[row[k:] for row in a];den=lcm(*(x.denominator for row in inv for x in row))
    if den>32768:return None
    scaled=[[int(x*den) for x in row] for row in inv]
    if max(abs(x) for row in scaled for x in row)>32768:return None
    c=w[:,cols].astype(np.int64)@np.array(scaled,np.int64)
    if np.max(np.abs(c))>32768:return None
    if not np.array_equal(c@b.astype(np.int64),den*w.astype(np.int64)):return None
    g=int(np.gcd.reduce(np.abs(c).ravel(),initial=den));return c//g,b,den//g


class FactorProjection:
    """Immutable-by-contract prepared factors, exact integer output via FP64.

    All dot-product absolute sums are bounded below 2**53; no TF32 or
    approximate factorization. CPU/CUDA Torch backend, no native CUDA claim.
    """
    def __init__(self,w,*,max_rank=16):
        import torch
        if not isinstance(w,torch.Tensor) or w.dtype!=torch.int8 or w.device.type not in ('cpu','cuda') or w.ndim!=2:raise ValueError('require signed INT4 tensor')
        f=discover_integer_factors(w.detach().cpu().contiguous().numpy(),max_rank)
        if f is None:raise ValueError('no certified bounded factorization')
        c,b,den=f;self.o,self.n=w.shape;self.rank=len(b);self.den=den
        bound=255*8*self.n*self.rank*int(abs(c).max())
        if bound>=2**53:raise ValueError('FP64 exact integer bound')
        self._c=torch.tensor(c,dtype=torch.float64,device=w.device).T.contiguous()
        self._b=torch.tensor(b,dtype=torch.float64,device=w.device).T.contiguous()
        self.storage_bytes=8*(self._c.numel()+self._b.numel());self.device=w.device
    def apply(self,x,*,zero_point=0):
        import torch
        if not isinstance(x,torch.Tensor) or x.device!=self.device or x.dtype!=torch.int8 or x.ndim<2 or x.shape[-1]!=self.n or not x.numel() or x.numel()>10000000 or x.numel()//self.n*self.o>10000000 or x.numel()//self.n*self.rank*(self.n+self.o)>200000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('factor input budget')
        a=x.double()
        if zero_point:a=a-zero_point
        y=(a@self._b)@self._c
        # The certified numerator and quotient are exactly representable.
        if self.den!=1:y=y/self.den
        return y.to(torch.int64)
