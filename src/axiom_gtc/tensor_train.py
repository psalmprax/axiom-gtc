"""Bounded exact rational tensor-train discovery, not approximate TT-SVD."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import math

_CAP=32
def _bounded(x):
    return type(x) is Fraction and x.numerator.bit_length()<=_CAP and x.denominator.bit_length()<=_CAP

@dataclass(frozen=True)
class TTCore:
    shape:tuple
    values:tuple

@dataclass(frozen=True)
class TensorTrainCertificate:
    shape:tuple
    cores:tuple
    @property
    def stored_coefficients(self):return sum(len(c.values) for c in self.cores)
    def verify(self,source):
        import numpy as np
        if type(source) is not np.ndarray or source.dtype!=np.int8 or tuple(source.shape)!=self.shape or not 2<=source.ndim<=6 or not 1<=source.size<=4096 or type(self.cores) is not tuple or len(self.cores)!=source.ndim:return False
        r=1
        for n,c in zip(self.shape,self.cores):
            if type(c) is not TTCore or type(c.shape) is not tuple or len(c.shape)!=3 or any(type(i) is not int for i in c.shape):return False
            a,b,z=c.shape
            if a!=r or b!=n or not 1<=z<=8 or type(c.values) is not tuple or len(c.values)!=a*b*z or not all(_bounded(x) for x in c.values):return False
            r=z
        if r!=1:return False
        # Independent exact contraction, with no search/pivot implementation reused.
        for ix in product(*(range(n) for n in self.shape)):
            state=[Fraction(1)]
            for j,c in zip(ix,self.cores):
                a,n,b=c.shape
                state=[sum((state[k]*c.values[(k*n+j)*b+l] for k in range(a)),Fraction(0)) for l in range(b)]
            if state[0]!=int(source[ix]):return False
        return True

def discover_tensor_train(source,*,max_rank=4):
    import numpy as np
    if type(source) is not np.ndarray or source.dtype!=np.int8 or not 2<=source.ndim<=6 or not 1<=source.size<=4096 or type(max_rank) is not int or not 1<=max_rank<=8:raise ValueError('TT budget')
    # Incremental exact column basis; factors are bounded rational numbers.
    def factor(data,m,n):
        basis=[];pivots=[];columns=[]
        for j in range(n):
            col=[data[i*n+j] for i in range(m)];coeff=[]
            for b,p in zip(basis,pivots):
                a=col[p];coeff.append(a)
                if a:col=[x-a*y for x,y in zip(col,b)]
                if not all(_bounded(x) for x in col):return None
            p=next((i for i,x in enumerate(col) if x),None)
            if p is not None:
                if len(basis)==max_rank:return None
                a=col[p];b=[x/a for x in col]
                if not _bounded(a) or not all(_bounded(x) for x in b):return None
                basis.append(b);pivots.append(p);coeff.append(a)
            if not all(_bounded(x) for x in coeff):return None
            columns.append(coeff)
        if not basis:
            basis=[[Fraction(0)]*m];columns=[[] for _ in range(n)]
        rank=len(basis)
        u=tuple(basis[k][i] for i in range(m) for k in range(rank))
        v=[columns[j][i] if i<len(columns[j]) else Fraction(0) for i in range(rank) for j in range(n)]
        return rank,u,v
    shape=tuple(source.shape);r=1;data=list(map(lambda x:Fraction(int(x)),source.flat));cores=[]
    for i,n in enumerate(shape[:-1]):
        m=r*n;rest=math.prod(shape[i+1:]);result=factor(data,m,rest)
        if result is None:return None
        rank,u,data=result;cores.append(TTCore((r,n,rank),u));r=rank
    cores.append(TTCore((r,shape[-1],1),tuple(data)))
    cert=TensorTrainCertificate(shape,tuple(cores))
    return cert if cert.stored_coefficients<source.size and cert.verify(source) else None
