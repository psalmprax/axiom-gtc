"""Exact subfield trace projections of recovered binary-field multipliers.

A projection accumulates only its k-bit result; it is NOT interchangeable with
an n-bit accumulator. A scalar trace phase needs Clifford CZs, no CCX or target.
"""
from functools import lru_cache
from axiom_gtc.omega_actual_tower import mul, powf, apply, invcols, horner, polynomial_tensor
from axiom_gtc.omega_tower_field import tensor

MOD = {1:3, 2:7, 3:11, 4:19, 6:67, 8:283, 12:4179}

def trace(x, p, k):
    n=p.bit_length()-1
    if k not in MOD or n%k: raise ValueError("subfield degree")
    z=0
    for _ in range(n//k):
        z^=x
        for _ in range(k): x=mul(x,x,p)
    return z

@lru_cache(maxsize=32)
def subfield(p,k):
    n=p.bit_length()-1
    if k not in MOD or n%k: raise ValueError("subfield degree")
    if k==1:return (1,)
    q=(1<<k)-1
    factors=[x for x in range(2,q+1) if q%x==0 and all(x%d for d in range(2,int(x**.5)+1))]
    for a in range(2,min(4096,1<<n)):
        h=powf(a,((1<<n)-1)//q,p)
        if any(powf(h,q//f,p)==1 for f in factors):continue
        x=1
        for _ in range(q):
            if horner([MOD[k]>>i&1 for i in range(k+1)],x,p)==0:
                return tuple(powf(x,i,p) for i in range(k))
            x=mul(x,h,p)
    raise ValueError("no bounded subfield generator")

@lru_cache(maxsize=32)
def coordinate_system(p,k):
    n=p.bit_length()-1; e=n//k; emb=subfield(p,k)
    lookup={apply(emb,x):x for x in range(1<<k)}
    for w in range(2,min(4096,1<<n)):
        B=[mul(powf(w,i,p),v,p) for i in range(e) for v in emb]
        try:reverse=invcols(B)
        except ValueError:continue
        return emb,lookup,w,reverse
    # Degree one extension: w=1 suffices.
    if e==1:return emb,lookup,1,invcols(emb)
    raise ValueError("no bounded tower generator")

def rows_of_columns(columns,k):
    return tuple(sum(((v>>i)&1)<<j for j,v in enumerate(columns)) for i in range(k))

def projection(c,k,beta=1):
    """Return rows P and rank-one terms for P(T(a,b)), all in physical bases."""
    n=c["degree"];p=c["polynomial"]
    if not 0<beta<1<<n:raise ValueError("weight")
    emb,lookup,w,rev=coordinate_system(p,k)
    left,right,out=(c[x] for x in ("left_to_poly","right_to_poly","poly_to_out"))
    P=rows_of_columns([lookup[trace(mul(beta,z,p),p,k)] for z in invcols(out)],k)
    L=[apply(rev,z) for z in left]; terms=[]
    local=(((1,1,1),) if k==1 else polynomial_tensor(MOD[k],2 if k==4 else 4) if k in (4,8) else tensor(k))
    for block in range(n//k):
        R=[lookup[trace(mul(mul(beta,powf(w,block,p),p),z,p),p,k)] for z in right]
        A=[(z>>(k*block))&((1<<k)-1) for z in L]
        terms.extend((sum(((a&v).bit_count()&1)<<j for j,v in enumerate(A)),
                      sum(((b&v).bit_count()&1)<<j for j,v in enumerate(R)),o) for a,b,o in local)
    return P,tuple(terms)

def scalar_phase(c,beta=1):
    """Clifford-only realization: CZ between each parity pair.
    Emit reversible basis transformations via caller; no work qubits required.
    """
    P,terms=projection(c,1,beta)
    return P[0],tuple((a,b) for a,b,o in terms)

def _parity(mask,offset):
    """CNOT network mapping a parity to its least-index participating wire."""
    if not mask:raise ValueError("empty parity")
    pivot=(mask&-mask).bit_length()-1
    return offset+pivot,[("CX",offset+j,offset+pivot) for j in range(mask.bit_length()) if j!=pivot and mask>>j&1]

def compile_accumulator(n,k,terms):
    """Reversible no-ancilla CNOT/CCX IR, restoring both n-bit inputs."""
    gates=[]
    for a,b,o in terms:
        if not (0<a<1<<n and 0<b<1<<n and 0<o<1<<k):raise ValueError("term")
        x,L=_parity(a,0);y,R=_parity(b,n);z,C=_parity(o,2*n)
        D=[("CX",t,s) for _,s,t in C]
        gates.extend(L+R+D+[("CCX",x,y,z)]+D[::-1]+R[::-1]+L[::-1])
    return tuple(gates)

def compile_phase(n,parities):
    """Exact phase e^(i*pi*B), no output register, no non-Clifford gates."""
    gates=[]
    for a,b in parities:
        if not(0<a<1<<n and 0<b<1<<n):raise ValueError("parity")
        x,L=_parity(a,0);y,R=_parity(b,n)
        gates.extend(L+R+[("CZ",x,y)]+R[::-1]+L[::-1])
    return tuple(gates)

def rebase(P,terms,requested):
    """Express a requested independent row basis of the same projected space."""
    if len(P)!=len(requested):raise ValueError("dimension")
    basis={}
    for i,row in enumerate(P):
        x=row;w=1<<i
        while x:
            t=x.bit_length()-1
            if t not in basis:basis[t]=(x,w);break
            y,z=basis[t];x^=y;w^=z
        else:raise ValueError("dependent projection")
    coefficients=[]
    for row in requested:
        x=row;w=0
        while x:
            t=x.bit_length()-1
            if t not in basis:raise ValueError("incompatible projection")
            y,z=basis[t];x^=y;w^=z
        coefficients.append(w)
    k=len(P)
    columns=[sum(((r>>j)&1)<<i for i,r in enumerate(coefficients)) for j in range(k)]
    invcols(columns) # Reject dependent requested rows, not just incompatible ones.
    return tuple((a,b,apply(columns,o)) for a,b,o in terms)

def compile_measurement_uncompute(n,k,terms,offset=None):
    """Clean k-bit product target via HMR + classically conditioned CZ only.

    Precondition: each target coordinate equals the corresponding bilinear
    output (not arbitrary dirty accumulator). Fresh independent outcome bits.
    HMR records a uniform X-basis measurement and resets its qubit to zero.
    """
    offset=2*n if offset is None else offset
    gates=[("HMR",offset+j,j) for j in range(k)]
    for a,b,o in terms:
        if not(0<a<1<<n and 0<b<1<<n and 0<o<1<<k):raise ValueError("term")
        x,L=_parity(a,0);y,R=_parity(b,n)
        gates.extend(L+R+[("IF_CZ",x,y,j) for j in range(k) if o>>j&1]+R[::-1]+L[::-1])
    return tuple(gates)
