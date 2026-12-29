"""Variable-leading locator root phase, using unequal truncated additive banks.

No monic normalization of locator is performed. The locator's actual leading
word is an independent coherent input and its degree may be lower (except the
zero polynomial, which is not an admitted locator). The evaluator already
contains the independently normalized root amplitudes. Runtime classical mask
ordering is unchanged. This does not construct the evaluator.
"""
from .r47_additive_root import _field,_validate,subspace_values,conversion,_add
from .r41_series_gates import _word
from .r45_measured_root import root_mark

def scan(m,d,builder,basis=None,maskbase=0,optimize_linear=False):
    if not 1<=m<1<<d:raise ValueError('degree')
    f=_field(d);basis=tuple(1<<i for i in range(d)) if basis is None else tuple(basis)
    _validate(d,basis)
    if builder.cbit<maskbase+f.order*d:raise ValueError('HMR overlaps input masks')
    t=subspace_values(d,basis)
    rconv=conversion(m,d,basis,optimize_linear);rconv=rconv[:len(rconv)//2]
    dconv=conversion(m+1,d,basis,optimize_linear);dconv=dconv[:len(dconv)//2]
    conv=rconv+tuple((o,tuple(q+m*d for q in qs),cl) for o,qs,cl in dconv)
    helpers=tuple(range((2*m+1)*d,(2*m+2)*d-1));p=_word(d,0);q=_word(d,m)
    def apply(k,hr,hd,z):
        for h,offset in ((hr,0),(hd,m)):
            for i in range(h):yield from _add(d,z,_word(d,offset+(1<<k)+i),_word(d,offset+i),optimize_linear)
    def rec(k,nr,nd,beta,path):
        if k<0:
            if beta:
                j=f.logs[beta]
                yield from root_mark(builder,q,p,tuple(range(maskbase+j*d,maskbase+(j+1)*d)),helpers)
            return
        lr,ld=min(nr,1<<k),min(nd,1<<k);hr,hd=max(0,nr-(1<<k)),max(0,nd-(1<<k))
        z=0
        if hr or hd:
            for j in range(k+1,d):
                if path>>j&1:z^=t[k][j]
            yield from apply(k,hr,hd,z)
        yield from rec(k-1,lr,ld,beta,path)
        if hr or hd:yield from apply(k,hr,hd,1)
        yield from rec(k-1,lr,ld,beta^basis[k],path^(1<<k))
        if hr or hd:yield from apply(k,hr,hd,z^1)
    yield from conv
    yield from rec(d-1,m,m+1,0,0)
    yield from conv[::-1]
