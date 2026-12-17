"""Bounded recursive exact outer-product discovery and independent replay.

The admitted domain is small signed integer tensors; this is not a general
rank decomposition oracle. A certificate stores factors, never dense output.
"""
from dataclasses import dataclass
import math
from itertools import product

@dataclass(frozen=True)
class SeparableCertificate:
    shape:tuple
    factors:tuple
    def verify(self,source):
        import numpy as np
        if type(source) is not np.ndarray or source.dtype!=np.int8 or tuple(source.shape)!=self.shape or not 1<=source.ndim<=8 or not 1<=source.size<=1000000:return False
        if type(self.factors) is not tuple or len(self.factors)!=source.ndim:return False
        for n,f in zip(self.shape,self.factors):
            if type(f) is not tuple or len(f)!=n or any(type(v) is not int or abs(v)>128 for v in f):return False
        # Independent Python-integer oracle, no search code or fixed-width products.
        return all(math.prod(self.factors[d][j] for d,j in enumerate(idx))==int(source[idx]) for idx in product(*(range(n) for n in self.shape)))
    @property
    def stored_coefficients(self):return sum(map(len,self.factors))

def discover_separable(source):
    import numpy as np
    if type(source) is not np.ndarray or source.dtype!=np.int8 or not 1<=source.ndim<=8 or not 1<=source.size<=1000000:raise ValueError('tensor search budget')
    def split(t):
        if t.ndim==1:return (tuple(map(int,t)),)
        m=t.reshape(t.shape[0],-1);nz=np.flatnonzero(m.any(axis=1))
        if not len(nz):return ((0,)*t.shape[0],)+tuple((1,)*n for n in t.shape[1:])
        row=m[nz[0]];g=int(np.gcd.reduce(np.abs(row)));v=row//g
        j=int(np.flatnonzero(v)[0]);u=m[:,j]//int(v[j])
        if not np.array_equal(u[:,None]*v[None,:],m):return None
        tail=split(v.reshape(t.shape[1:]))
        return None if tail is None else (tuple(map(int,u)),)+tail
    parts=split(source.astype(np.int64))
    if parts is None:return None
    cert=SeparableCertificate(tuple(source.shape),parts)
    return cert if cert.verify(source) and cert.stored_coefficients<source.size else None

def shared_row_dictionary(weights):
    """Exact common rows across nonidentical INT8 matrices; independent replay."""
    import numpy as np
    if type(weights) not in (tuple,list) or not 1<=len(weights)<=64 or any(type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not w.size for w in weights) or any(w.shape[1]!=weights[0].shape[1] for w in weights) or sum(w.size for w in weights)>4000000:raise ValueError('row dictionary budget')
    dictionary=[];index={};maps=[]
    for w in weights:
        ids=[]
        for row in w:
            key=row.tobytes()
            if key not in index:index[key]=len(dictionary);dictionary.append(row.copy())
            ids.append(index[key])
        maps.append(np.array(ids,dtype=np.int32))
    table=np.stack(dictionary)
    if not all(np.array_equal(table[i],w) for i,w in zip(maps,weights)):raise ValueError('dictionary replay')
    if table.nbytes+sum(i.nbytes for i in maps)>=sum(w.nbytes for w in weights):return None
    return table,tuple(maps)
