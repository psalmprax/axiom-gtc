"""Exact additive Gray-code root scan for the R46 normalized-evaluator stage.

Lucas's theorem in characteristic two factors a polynomial translation into
independent bit shears on coefficient indices. Moving through the additive
field with a cost-selected Gray basis replaces the multiplicative advance
and repeated accumulation chart. No new quantum storage or approximation.
This still requires an already-normalized evaluator and is not a decoder.
"""
from functools import lru_cache
from .r41_series_transcript import Field
from .r41_series_gates import _word
from .r45_projective import lx
from .r45_measured_root import root_mark

@lru_cache(None)
def _field(d):return Field(d)

@lru_cache(None)
def shear_counts(m):
    if type(m) is not int or m<1:raise ValueError('degree')
    return tuple((2*sum(bool(i&(1<<k)) for i in range(m)),int(bool(m&(1<<k)))) for k in range(m.bit_length()))

def translation_cost(m,d,a):
    f=_field(d)
    if type(a) is not int or not 1<=a<f.size:raise ValueError('nonzero field vector')
    cx=x=0;z=a
    for n,mon in shear_counts(m):
        cx+=n*sum(f.mul(z,1<<i).bit_count() for i in range(d));x+=mon*z.bit_count();z=f.square(z)
    return cx,x

@lru_cache(None)
def optimized_basis(m,d):
    """Select min-total CX independent vectors by binary matroid greedy.

    This is optimal for its scalar per-translation cost and fixed reflected
    Gray flip multiplicities, not for all Hamiltonian walks or CNOT circuits.
    """
    f=_field(d);piv={};basis=[]
    for cost,x,a in sorted((*translation_cost(m,d,i),i) for i in range(1,f.size)):
        v=a
        while v:
            j=v.bit_length()-1
            if j in piv:v^=piv[j]
            else:piv[j]=v;basis.append(a);break
        if len(basis)==d:return tuple(basis)
    raise ValueError('rank')

@lru_cache(None)
def translation_template(m,d,a):
    """R and monic D in their original coefficient registers, translate z->z+a."""
    f=_field(d);z=a;out=[]
    for k in range(m.bit_length()):
        step=1<<k;cols=tuple(f.mul(z,1<<i) for i in range(d))
        for i in range(m):
            if i&step:
                j=i^step
                out.extend(lx(cols,_word(d,i),_word(d,j)))
                out.extend(lx(cols,_word(d,m+i),_word(d,m+j)))
        if m&step:
            j=m^step
            out.extend(('X',(q,),()) for k,q in enumerate(_word(d,m+j)) if z>>k&1)
        z=f.square(z)
    return tuple(out)

def points(d,basis):
    if len(basis)!=d:raise ValueError('basis length')
    f=_field(d);x=0;seen={0}
    for k in range(1,f.size):
        j=(k&-k).bit_length()-1;a=basis[j];x^=a
        if not 0<x<f.size or x in seen:raise ValueError('dependent field basis')
        seen.add(x);yield a,x,f.logs[x]

def gray_scan(m,d,builder,maskbase=0,basis=None):
    f=_field(d)
    if not 1<=m<=f.order or d<2:raise ValueError('degree')
    basis=optimized_basis(m,d) if basis is None else tuple(basis)
    helpers=tuple(range(2*m*d,2*m*d+d-1));p=_word(d,0);q=_word(d,m)
    x=0
    for a,x,j in points(d,basis):
        yield from translation_template(m,d,a)
        yield from root_mark(builder,q,p,tuple(range(maskbase+j*d,maskbase+(j+1)*d)),helpers)
    # Translation by the final additive point is its own inverse in char 2.
    if x:yield from translation_template(m,d,x)
