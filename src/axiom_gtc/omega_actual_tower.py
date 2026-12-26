"""Generate tower interpolation multipliers in recovered *actual* field bases.
No additional qubits; coefficients transformed into the original three banks.
GF(2^24): GF(16) six-coefficient tower, 11 evaluations x 9 products.
GF(2^12): GF(8) four-coefficient tower, 7 evaluations x 6 products.
"""
from functools import lru_cache
from axiom_gtc.omega_tower_field import tensor as small_tensor
def mul(a,b,p):
    z=0;n=p.bit_length()-1
    while b:
        if b&1:z^=a
        b>>=1;a<<=1
        if a>>n:a^=p
    return z
def powf(a,k,p):
    z=1
    while k:
        if k&1:z=mul(z,a,p)
        a=mul(a,a,p);k>>=1
    return z
def apply(c,x):
    z=0
    while x:
        b=x&-x;z^=c[b.bit_length()-1];x^=b
    return z
def invcols(c):
    n=len(c);a=[sum(((x>>j)&1)<<i for i,x in enumerate(c))|(1<<(n+j)) for j in range(n)]
    for i in range(n):
        k=next((k for k in range(i,n) if a[k]>>i&1),None)
        if k is None:raise ValueError('singular')
        a[k],a[i]=a[i],a[k]
        for j in range(n):
            if i!=j and a[j]>>i&1:a[j]^=a[i]
    return [sum(((r>>(n+i))&1)<<j for j,r in enumerate(a)) for i in range(n)]
def horner(v,x,p):
    z=0
    for a in reversed(v):z=mul(z,x,p)^a
    return z
def interp(rows,p):
    n=len(rows);q=p.bit_length()-1;A=[list(r)+[int(i==j) for j in range(n)] for i,r in enumerate(rows)]
    for i in range(n):
        k=next(j for j in range(i,n) if A[j][i]);A[k],A[i]=A[i],A[k];m=powf(A[i][i],(1<<q)-2,p)
        A[i]=[mul(m,z,p) for z in A[i]]
        for j in range(n):
            if j!=i and A[j][i]:
                b=A[j][i];A[j]=[x^mul(b,y,p) for x,y in zip(A[j],A[i])]
    return [r[n:] for r in A]
@lru_cache(maxsize=256)
def polynomial_tensor(p,k):
    d=p.bit_length()-1;sp={2:7,3:11,4:19}[k];e=d//k
    if d%k or 2*e-1>1<<k:raise ValueError('tower')
    q=(1<<k)-1;root=None
    for a in range(2,min(4096,1<<d)):
        h=powf(a,((1<<d)-1)//q,p)
        if len({powf(h,j,p) for j in range(q)})!=q:continue
        root=next((powf(h,j,p) for j in range(q) if horner([sp>>i&1 for i in range(k+1)],powf(h,j,p),p)==0),None)
        if root is not None:break
    if root is None:raise ValueError('no bounded subfield generator')
    emb=[powf(root,i,p) for i in range(k)]
    for w in range(2,min(4096,1<<d)):
        B=[mul(emb[j],powf(w,i,p),p) for i in range(e) for j in range(k)]
        try:R=invcols(B);break
        except ValueError:continue
    else:raise ValueError('no tower generator')
    pts=list(range(2*e-1))
    I=interp([[powf(x,j,sp) for j in range(len(pts))] for x in pts],sp)
    terms=small_tensor(k) if k<4 else polynomial_tensor(sp,2)
    result=[]
    for j,x in enumerate(pts):
        L=horner([apply(emb,I[i][j]) for i in range(len(pts))],w,p)
        Ev=[horner([(c>>(k*i))&q for i in range(e)],x,sp) for c in R]
        for a,b,o in terms:
            l=sum(((a&v).bit_count()&1)<<i for i,v in enumerate(Ev))
            r=sum(((b&v).bit_count()&1)<<i for i,v in enumerate(Ev))
            result.append((l,r,mul(L,apply(emb,o),p)))
    return tuple(result)
def recover_terms(c):
    d=c['degree'];p=c['polynomial'];a,b,o=(c[k] for k in ('left_to_poly','right_to_poly','poly_to_out'))
    return tuple((sum(((x&v).bit_count()&1)<<i for i,v in enumerate(a)),sum(((y&v).bit_count()&1)<<i for i,v in enumerate(b)),apply(o,z)) for x,y,z in polynomial_tensor(p,3 if d==12 else 4))
