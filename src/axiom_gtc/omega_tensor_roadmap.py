"""Experimental exact GF(2) tensor-expression search and packed CPU execution.

Each two-term move preserves the trilinear tensor; candidate certification is
external. The weight heuristic is not a gate-count or hardware claim.
"""
from collections import defaultdict
import numpy as np


def _terms(n, terms):
    if type(n) is not int or not 1<=n<=32:raise ValueError('width')
    t=tuple(tuple(r) for r in terms)
    if len(t)>512 or any(len(r)!=3 or any(type(v) is not int or not 0<v<1<<n for v in r) for r in t):raise ValueError('terms')
    return t


def _merge(terms):
    t=tuple(sorted(terms))
    while True:
        start=t
        for i in range(3):
            other=tuple(j for j in range(3) if j!=i);d=defaultdict(int)
            for r in t:d[tuple(r[j] for j in other)]^=r[i]
            new=[]
            for a,x in d.items():
                if x:
                    r=[0]*3;r[i]=x;r[other[0]],r[other[1]]=a;new.append(tuple(r))
            t=tuple(sorted(new))
        if t==start:return t


def _cost(t):return len(t),sum(sum(x.bit_count() for x in r) for r in t)


def refine(n,terms,*,steps=12):
    """Monotonic pair search with exact rank-one merge/cancellation.

    Shared axis A: A⊗B⊗C + A⊗D⊗E = A⊗B⊗(C+E) + A⊗(B+D)⊗E.
    Examine both directions and all axes. Independent tensor/gate cert required.
    """
    if type(steps) is not int or not 0<=steps<=128:raise ValueError('budget')
    original=_terms(n,terms);t=_merge(original);scans=0;moves=0
    for _ in range(steps):
        best=None;old=_cost(t)
        for axis in range(3):
            b,c=[i for i in range(3) if i!=axis];groups=defaultdict(list)
            for j,r in enumerate(t):groups[r[axis]].append(j)
            for ids in groups.values():
                for i in ids:
                    for j in ids:
                        if i==j:continue
                        a,z=t[i],t[j];u=list(a);v=list(z);u[c]^=z[c];v[b]^=a[b];scans+=1
                        delta=(sum(x.bit_count() for x in u)+sum(x.bit_count() for x in v)-sum(x.bit_count() for x in a)-sum(x.bit_count() for x in z))
                        # Candidate merge can reduce rank even if weight increases.
                        if delta>=0 and all(u) and all(v):continue
                        changed=_merge([r for k,r in enumerate(t) if k not in (i,j)]+[tuple(r) for r in (u,v) if all(r)])
                        key=(_cost(changed),changed)
                        if key[0]<old and (best is None or key<best):best=key
        if best is None:break
        t=best[1];moves+=1
    return {'terms':t,'original_cost':_cost(original),'cost':_cost(t),'pair_trials':scans,'accepted_moves':moves,'step_limit':steps}


def packed_bilinear(n,terms,a,b):
    """Evaluate vector batches in exact packed integer coordinates."""
    t=_terms(n,terms);a=np.asarray(a);b=np.asarray(b)
    if a.shape!=b.shape or a.ndim!=1 or not 1<=len(a)<=65536 or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu' or np.any(a<0) or np.any(b<0) or np.any(a>=1<<n) or np.any(b>=1<<n):raise ValueError('input lanes')
    if not t:return np.zeros(a.shape,np.uint32)
    m=np.asarray(t,np.uint32);a=a.astype(np.uint32,copy=False);b=b.astype(np.uint32,copy=False)
    r=[]
    for i in range(0,len(a),2048):
        l=np.bitwise_count(a[i:i+2048,None]&m[None,:,0])&1
        h=np.bitwise_count(b[i:i+2048,None]&m[None,:,1])&1
        r.append(np.bitwise_xor.reduce(np.where(l&h,m[None,:,2],np.uint32(0)),axis=1))
    return np.concatenate(r)


def alternate_tower_terms(certificate, *, chart='infinity'):
    """Projective interpolation including infinity, in the recovered actual bases.

    The infinity evaluation extracts the leading coefficient; no additional
    ancilla is required. Explicitly certify the decomposition before compiling.
    """
    from .omega_actual_tower import apply
    d=certificate['degree'];p=certificate['polynomial']
    if d not in (12,24) or type(p) is not int or p.bit_length()!=d+1 or chart not in ('infinity','shifted_infinity'):raise ValueError('tower chart')
    a,b,o=(certificate[key] for key in ('left_to_poly','right_to_poly','poly_to_out'))
    return tuple((sum(((x&v).bit_count()&1)<<i for i,v in enumerate(a)),
                  sum(((y&v).bit_count()&1)<<i for i,v in enumerate(b)),
                  apply(o,z)) for x,y,z in _projective_tensor(p,3 if d==12 else 4,chart))


from functools import lru_cache


@lru_cache(maxsize=256)
def _projective_tensor(p,k,chart):
    from .omega_actual_tower import mul,powf,apply,invcols,horner,interp,polynomial_tensor
    from .omega_tower_field import tensor as small_tensor
    d=p.bit_length()-1;sp={3:11,4:19}[k];e=d//k;q=(1<<k)-1
    root=None
    for a in range(2,min(4096,1<<d)):
        h=powf(a,((1<<d)-1)//q,p)
        if len({powf(h,j,p) for j in range(q)})!=q:continue
        root=next((powf(h,j,p) for j in range(q) if horner([sp>>i&1 for i in range(k+1)],powf(h,j,p),p)==0),None)
        if root is not None:break
    if root is None:raise ValueError('subfield')
    emb=[powf(root,i,p) for i in range(k)]
    for w in range(2,min(4096,1<<d)):
        B=[mul(emb[j],powf(w,i,p),p) for i in range(e) for j in range(k)]
        try:R=invcols(B);break
        except ValueError:continue
    else:raise ValueError('tower basis')
    finite=list(range(2*e-2))
    if chart=='shifted_infinity':finite=[x^q for x in finite]
    m=2*e-1
    I=interp([[powf(x,j,sp) for j in range(m)] for x in finite]+[[0]*(m-1)+[1]],sp)
    terms=small_tensor(k) if k<4 else polynomial_tensor(sp,2)
    result=[]
    for j,x in enumerate(finite+[None]):
        L=horner([apply(emb,I[i][j]) for i in range(m)],w,p)
        Ev=[(r>>(k*(e-1)))&q if x is None else horner([(r>>(k*i))&q for i in range(e)],x,sp) for r in R]
        for a,b,o in terms:
            l=sum(((a&v).bit_count()&1)<<i for i,v in enumerate(Ev))
            r=sum(((b&v).bit_count()&1)<<i for i,v in enumerate(Ev))
            result.append((l,r,mul(L,apply(emb,o),p)))
    return tuple(result)
