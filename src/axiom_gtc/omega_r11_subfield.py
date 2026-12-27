"""Experimental GF(2^24) via a GF(2^6) quartic projective tower.
A 14-term local GF64 decomposition would imply 98 terms, but the residual
code packing bound excludes rank 14. Exact rank 15 gives 105 terms in this
seven-evaluation architecture. External tensor certification required.
"""
from functools import lru_cache
from .omega_actual_tower import mul,powf,apply,invcols,horner,interp
from .omega_tower_field import tensor as small_tensor

def tower_from_gf64(certificate,inner=None):
    if certificate['degree']!=24:raise ValueError('degree')
    terms=tuple(tuple(r) for r in (small_tensor(6) if inner is None else inner))
    if not 15<=len(terms)<=64 or any(len(r)!=3 or any(type(v) is not int or not 0<v<64 for v in r) for r in terms):raise ValueError('inner terms')
    for i in range(6):
        for j in range(6):
            v=0
            for a,b,o in terms:
                if a>>i&1 and b>>j&1:v^=o
            if v!=mul(1<<i,1<<j,67):raise ValueError('inner tensor mismatch')
    p=certificate['polynomial'];a,b,o=(certificate[k] for k in ('left_to_poly','right_to_poly','poly_to_out'))
    return tuple((sum(((x&v).bit_count()&1)<<i for i,v in enumerate(a)),sum(((y&v).bit_count()&1)<<i for i,v in enumerate(b)),apply(o,z)) for x,y,z in _tower(p,terms))

@lru_cache(maxsize=32)
def _tower(p,terms):
    d=24;k=6;sp=67;e=4;q=63
    if type(p) is not int or p.bit_length()!=25:raise ValueError('polynomial')
    root=None
    for a in range(2,4096):
        h=powf(a,((1<<d)-1)//q,p)
        if len({powf(h,j,p) for j in range(q)})!=q:continue
        root=next((powf(h,j,p) for j in range(q) if horner([sp>>i&1 for i in range(k+1)],powf(h,j,p),p)==0),None)
        if root is not None:break
    if root is None:raise ValueError('no bounded subfield generator')
    emb=[powf(root,i,p) for i in range(k)]
    for w in range(2,4096):
        B=[mul(emb[j],powf(w,i,p),p) for i in range(e) for j in range(k)]
        try:R=invcols(B);break
        except ValueError:continue
    else:raise ValueError('no tower generator')
    pts=list(range(6))+[None];m=7
    I=interp([[powf(x,j,sp) if x is not None else int(j==m-1) for j in range(m)] for x in pts],sp);result=[]
    for j,x in enumerate(pts):
        L=horner([apply(emb,I[i][j]) for i in range(m)],w,p)
        Ev=[(r>>(k*(e-1)))&q if x is None else horner([(r>>(k*i))&q for i in range(e)],x,sp) for r in R]
        for a,b,o in terms:
            l=sum(((a&v).bit_count()&1)<<i for i,v in enumerate(Ev));r=sum(((b&v).bit_count()&1)<<i for i,v in enumerate(Ev))
            result.append((l,r,mul(L,apply(emb,o),p)))
    return tuple(result)
