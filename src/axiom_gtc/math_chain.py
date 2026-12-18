"""Bounded mathematical chain superoptimisation and persistent factor algebra."""
from dataclasses import dataclass
from fractions import Fraction as F
import numpy as np
from .structure_portfolio import discover,verify,operation_estimate

@dataclass(frozen=True)
class ChainPlan:
    routes:tuple
    source_ops:int
    selected_ops:int
    eliminated:int
    def apply(self,x):
        if type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2:raise ValueError('input')
        for p in self.routes:
            if x.dtype!=np.int16:
                if np.any(x<-32768) or np.any(x>32767):raise OverflowError('intermediate int16 contract')
                x=x.astype(np.int16)
            x=p.apply(x)
        return x

def compile_chain(weights):
    """Compose only consecutive linear maps, bounded by exact int8 coefficients.

    Dynamic programming minimizes estimated scalar arithmetic count; each candidate
    is independently verified. Intermediate range for unfused maps is checked.
    """
    if type(weights) is not tuple or not 1<=len(weights)<=8 or any(type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not 1<=w.size<=16384 or max(w.shape)>128 for w in weights) or any(b.shape[1]!=a.shape[0] for a,b in zip(weights,weights[1:])):raise ValueError('chain domain')
    states={0:(0,())}
    for i in range(len(weights)):
        cost,route=states[i];z=weights[i].astype(object)
        for j in range(i,len(weights)):
            if j>i:z=weights[j].astype(object)@z
            if np.any(z<-128) or np.any(z>127):continue
            w=np.asarray(z,dtype=np.int8);p=discover(w,depth=1)
            if not verify(p,w):raise AssertionError('structure verification')
            c=cost+operation_estimate(p)
            if j+1 not in states or c<states[j+1][0]:states[j+1]=(c,route+(p,))
    c,p=states[len(weights)]
    return ChainPlan(p,2*sum(w.size for w in weights),c,len(weights)-len(p))

@dataclass(frozen=True)
class PolynomialApprox:
    coefficients:tuple
    radius:F
    error:F
    # Geometric series for 1/(1+x), |x| <= radius < 1.
    def verify(self):
        return type(self.radius) is F and 0<=self.radius<1 and 1<=len(self.coefficients)<=33 and self.coefficients==tuple(F((-1)**i) for i in range(len(self.coefficients))) and self.error==self.radius**len(self.coefficients)/(1-self.radius)

def reciprocal_series(radius,degree):
    if type(radius) is not F or not 0<=radius<1 or type(degree) is not int or not 0<=degree<=32:raise ValueError('reciprocal domain')
    p=PolynomialApprox(tuple(F((-1)**i) for i in range(degree+1)),radius,radius**(degree+1)/(1-radius))
    if not p.verify():raise AssertionError('reciprocal certificate')
    return p

def apply_polynomial(x,coefficients):
    """Exact integer polynomial on factored activation, no dense expansion."""
    from .factored_activation import FactoredActivation
    if type(x) is not FactoredActivation or type(coefficients) is not tuple or not 1<=len(coefficients)<=9 or any(type(c) is not int or c.bit_length()>32 for c in coefficients):raise ValueError('polynomial budget')
    one=FactoredActivation(tuple((1,) for _ in x.left),(tuple(1 for _ in x.right[0]),))
    def const(c):return FactoredActivation(one.left,(tuple(c for _ in one.right[0]),))
    y=const(coefficients[-1])
    for c in reversed(coefficients[:-1]):
        y=y.hadamard(x)
        if c:y=y.add(const(c))
    return y

def factor_linear(x,w):
    from .factored_float import FloatFactors
    if type(x) is not FloatFactors or type(w) is not np.ndarray or w.dtype!=np.float64 or w.ndim!=2 or w.shape[1]!=x.shape[1] or not np.isfinite(w).all():raise ValueError('linear contract')
    return FloatFactors(x.left,x.right@w.T)

def recompress(x,rank):
    """QR/SVD of small factor core; never form the dense activation.
    Frobenius residual is measured in floating arithmetic, not certified.
    """
    from .factored_float import FloatFactors
    if type(x) is not FloatFactors or type(rank) is not int or not 1<=rank<=x.left.shape[1]:raise ValueError('rank contract')
    q,r=np.linalg.qr(x.left,mode='reduced');v,s=np.linalg.qr(x.right.T,mode='reduced')
    u,z,h=np.linalg.svd(r@s.T,full_matrices=False);k=min(rank,len(z))
    return FloatFactors((q@u[:,:k])*z[:k],h[:k]@v.T),float(np.linalg.norm(z[k:]))
