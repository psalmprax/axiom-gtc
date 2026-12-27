"""Experimental non-enumerative legal-syndrome support recovery.
Berlekamp–Massey + root search + Vandermonde recovery; not reversible lowering.
"""
from .omega_adelic import gf_mul
def field(p):
    n=p.bit_length()-1;size=1<<n
    if not 2<=n<=12:raise ValueError('field degree')
    # Pick a primitive element, verify full cycle.
    for a in range(2,size):
        z=1;exp=[];seen=set()
        while z not in seen:
            seen.add(z);exp.append(z);z=gf_mul(z,a,p)
        if z==1 and len(exp)==size-1:break
    else:raise ValueError('no primitive field element')
    log={x:i for i,x in enumerate(exp)};mod=size-1
    def mul(a,b):return exp[(log[a]+log[b])%mod] if a and b else 0
    def div(a,b):
        if not b:raise ValueError('division by zero')
        return exp[(log[a]-log[b])%mod] if a else 0
    return exp,mul,div
def recover(p,syndrome,t):
    n=p.bit_length()-1
    if type(t) is not int or not 1<=t<=64 or len(syndrome)!=2*t or any(type(x) is not int or not 0<=x<1<<n for x in syndrome):raise ValueError('syndrome')
    pts,mul,div=field(p);C=[1];B=[1];L=0;m=1;b=1
    for i,x in enumerate(syndrome):
        d=x
        for j in range(1,L+1):d^=mul(C[j] if j<len(C) else 0,syndrome[i-j])
        if not d:m+=1;continue
        T=C.copy();c=div(d,b)
        if len(C)<len(B)+m:C.extend([0]*(len(B)+m-len(C)))
        for j,y in enumerate(B):C[j+m]^=mul(c,y)
        if 2*L<=i:L=i+1-L;B=T;b=d;m=1
        else:m+=1
    C=(C+[0]*(L+1))[:L+1]
    if L>t:raise ValueError('locator degree')
    # C(z)=1+c1*z+...+cL*z^L. Evaluate reciprocal directly at each x.
    loc=[]
    for x in pts:
        z=0
        for c in C:z=mul(z,x)^c
        if not z:loc.append(x)
    if len(loc)!=L:raise ValueError('invalid locator')
    A=[]
    powers=loc.copy()
    for i in range(L):
        A.append(powers+[syndrome[i]]);powers=[mul(a,b) for a,b in zip(powers,loc)]
    for j in range(L):
        k=next((k for k in range(j,L) if A[k][j]),None)
        if k is None:raise ValueError('singular locator')
        A[j],A[k]=A[k],A[j];q=A[j][j];A[j]=[div(a,q) for a in A[j]]
        for k in range(L):
            if k!=j:
                q=A[k][j];A[k]=[a^mul(q,b) for a,b in zip(A[k],A[j])]
    return {'locator':C,'support':[[x,A[i][-1]] for i,x in enumerate(loc)]}
