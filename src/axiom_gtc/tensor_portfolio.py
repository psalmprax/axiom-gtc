"""Exact bounded Tucker factorisation and representation portfolio."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product,permutations
import math
from .tensor_train import discover_tensor_train

def bounded(x):return type(x) is Fraction and x.numerator.bit_length()<=31 and x.denominator.bit_length()<=31

@dataclass(frozen=True)
class TuckerCertificate:
    shape:tuple
    ranks:tuple
    factors:tuple
    core:tuple
    @property
    def stored_coefficients(self):return len(self.core)+sum(map(len,self.factors))
    def verify(self,source):
        import numpy as np
        if type(source) is not np.ndarray or source.dtype!=np.int8 or tuple(source.shape)!=self.shape or not 2<=source.ndim<=5 or not 1<=source.size<=4096 or type(self.ranks) is not tuple or len(self.ranks)!=source.ndim or any(type(r) is not int or not 1<=r<=8 or r>n for r,n in zip(self.ranks,self.shape)):return False
        k=math.prod(self.ranks)
        if source.size*k>200000 or type(self.core) is not tuple or len(self.core)!=k or not all(bounded(x) for x in self.core) or type(self.factors) is not tuple or len(self.factors)!=source.ndim:return False
        if any(type(f) is not tuple or len(f)!=n*r or not all(bounded(x) for x in f) for n,r,f in zip(self.shape,self.ranks,self.factors)):return False
        indices=list(product(*(range(r) for r in self.ranks)))
        for ix in product(*(range(n) for n in self.shape)):
            value=sum((c*math.prod(f[i*r+j] for f,i,r,j in zip(self.factors,ix,self.ranks,ri)) for c,ri in zip(self.core,indices)),Fraction(0))
            if value!=int(source[ix]):return False
        return True

def discover_tucker(source,*,max_rank=4):
    import numpy as np
    if type(source) is not np.ndarray or source.dtype!=np.int8 or not 2<=source.ndim<=5 or not 1<=source.size<=4096 or type(max_rank) is not int or not 1<=max_rank<=8:raise ValueError('Tucker budget')
    a=np.array([Fraction(int(x)) for x in source.flat],dtype=object).reshape(source.shape);factors=[];ranks=[]
    for axis,n in enumerate(source.shape):
        moved=np.moveaxis(a,axis,0);m=moved.reshape(n,-1);basis=[];pivots=[];coeffs=[]
        for j in range(m.shape[1]):
            col=list(m[:,j]);cs=[]
            for b,p in zip(basis,pivots):
                v=col[p];cs.append(v)
                if v:col=[x-v*y for x,y in zip(col,b)]
                if not all(bounded(x) for x in col):return None
            p=next((i for i,x in enumerate(col) if x),None)
            if p is not None:
                if len(basis)==max_rank:return None
                v=col[p];b=[x/v for x in col]
                if not bounded(v) or not all(bounded(x) for x in b):return None
                basis.append(b);pivots.append(p);cs.append(v)
            coeffs.append(cs)
        if not basis:basis=[[Fraction(0)]*n]
        r=len(basis);ranks.append(r)
        factors.append(tuple(basis[j][i] for i in range(n) for j in range(r)))
        rest=np.array([coeffs[j][i] if i<len(coeffs[j]) else Fraction(0) for i in range(r) for j in range(m.shape[1])],dtype=object).reshape((r,*moved.shape[1:]))
        a=np.moveaxis(rest,0,axis)
    cert=TuckerCertificate(tuple(source.shape),tuple(ranks),tuple(factors),tuple(a.flat))
    return cert if cert.stored_coefficients<source.size and cert.verify(source) else None

def discover_portfolio(source,*,max_rank=4,max_orders=6):
    """Compare sparse, dense, Tucker and permuted TT logical payloads.

    Bytes are an explicit fixed-width encoding estimate, not Python RSS:
    int8 dense; 32-bit flat index + int8 value; 8 bytes per rational plus shape
    metadata. A certificate is returned only after independent verification.
    """
    import numpy as np
    if type(source) is not np.ndarray or source.dtype!=np.int8 or not 2<=source.ndim<=5 or not 1<=source.size<=4096 or type(max_orders) is not int or not 1<=max_orders<=12:raise ValueError('portfolio budget')
    best=(source.nbytes,'dense',None)
    ids=np.flatnonzero(source);sp=(ids.astype(np.int32),source.flat[ids].copy())
    if 5*len(ids)<best[0]:best=(5*len(ids),'sparse',sp)
    t=discover_tucker(source,max_rank=max_rank)
    if t is not None and 8*t.stored_coefficients+8*source.ndim<best[0]:best=(8*t.stored_coefficients+8*source.ndim,'tucker',t)
    from itertools import islice
    for order in islice(permutations(range(source.ndim)),max_orders):
        x=np.ascontiguousarray(source.transpose(order));c=discover_tensor_train(x,max_rank=max_rank)
        if c is not None and c.verify(x):
            cost=8*c.stored_coefficients+16*source.ndim
            if cost<best[0]:best=(cost,'tensor_train',(order,c))
    return {'logical_payload_bytes':best[0],'route':best[1],'representation':best[2],'dense_bytes':source.nbytes}
