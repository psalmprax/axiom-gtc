"""Independent GF(4^6) CRT multiplier construction for typed FF research.

Five degree-one projective locations plus three irreducible degree-two
residues determine the degree-ten product. Each quadratic-residue operation
uses three GF(4) products. Recover all outputs from *every* bit-basis pair,
not random samples. Based on the CRT approach described in the MIT-licensed
MaricelPS/verifiable-quantum-compilation dqi/gf4_mul.py (23cbf3b, December 2026);
this implementation is independently expressed using GTC field operators.
"""
from .omega_actual_tower import mul, powf, invcols, apply


def _f4(a,b):
    return mul(a,b,7)


def _eval(c,a):
    t=0
    for x in reversed(c):t=_f4(t,a)^x
    return t


def _res(c,q):
    c=list(c);a,b=q
    for i in range(len(c)-1,1,-1):
        c[i-1]^=_f4(c[i],a);c[i-2]^=_f4(c[i],b)
    return c[0],c[1]


def _forms(c,quads):
    v=[_eval(c,x) for x in range(4)]+[c[-1]]
    for q in quads:
        a,b=_res(c,q);v.extend((a,b,a^b))
    return tuple(bit for w in v for bit in (w&1,w>>1,(w^(w>>1))&1))


def _solve_vector(rows,n):
    pivots={}
    for a,b in rows:
        while a:
            j=a.bit_length()-1
            if j not in pivots: pivots[j]=(a,b);break
            l,r=pivots[j];a^=l;b^=r
        else:
            if b: raise ValueError('inconsistent CRT span')
    x=[0]*n
    for j,(a,b) in sorted(pivots.items()):
        for k in range(j):
            if a>>k&1:b^=x[k]
        x[j]=b
    return x


def crt42(p,root,generator,quadratics=(0,1,2)):
    """42-term symmetric rank-one tensor in polynomial basis; exact basis bind."""
    n=p.bit_length()-1
    if n!=12 or not 1<=root<4096 or not 1<=generator<4096:
        raise ValueError('bounded GF4096 CRT')
    if mul(root,root,p)!=(root^1):raise ValueError('not GF4 generator')
    basis=[]
    for j in range(6):
        c=powf(generator,j,p);basis.extend((c,mul(c,root,p)))
    inverse=invcols(basis)
    quads=[(a,b) for a in range(4) for b in range(1,4) if all(_f4(x,x)^_f4(a,x)^b for x in range(4))]
    if len(quads)!=6:raise AssertionError('GF4 irreducible quadratics')
    # Three distinct irreducibles plus four finite points and infinity.
    if len(quadratics)!=3 or len(set(quadratics))!=3 or any(type(q) is not int or not 0<=q<6 for q in quadratics):raise ValueError('quadratic chart')
    forms_by_basis=[_forms([(z>>(2*i))&3 for i in range(6)],[quads[q] for q in quadratics]) for z in inverse]
    if any(len(r)!=42 for r in forms_by_basis):raise AssertionError('rank')
    cols=[sum(v<<k for k,v in enumerate(r)) for r in forms_by_basis]
    masks=[sum(((v>>j)&1)<<i for i,v in enumerate(cols)) for j in range(42)]
    out=_solve_vector(((a&b,mul(1<<i,1<<j,p)) for i,a in enumerate(cols) for j,b in enumerate(cols)),42)
    if any(not a or not b for a,b in zip(masks,out)):raise ValueError('rank-one degeneracy')
    return tuple((a,a,b) for a,b in zip(masks,out))
