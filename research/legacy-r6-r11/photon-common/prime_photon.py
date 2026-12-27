"""Exact cyclotomic Fourier photonic amplitudes and translation symmetry."""
from functools import lru_cache
from itertools import permutations
from math import gcd, factorial, prod

def factorization(n):
    if type(n) is not int or n<2:raise ValueError("integer >=2 required")
    f=[];d=2
    while d*d<=n:
        k=0
        while n%d==0:n//=d;k+=1
        if k:f.append((d,k))
        d+=1
    if n>1:f.append((n,1))
    return tuple(f)

def div_exact(a,b):
    a=list(a);q=[0]*(len(a)-len(b)+1)
    if b[-1]!=1:raise ValueError("monic divisor needed")
    for j in reversed(range(len(q))):
        q[j]=a[j+len(b)-1]
        for k,v in enumerate(b):a[j+k]-=q[j]*v
    if any(a):raise ArithmeticError("not exactly divisible")
    return tuple(q)
@lru_cache(maxsize=256)
def cyclotomic(n):
    if n==1:return (-1,1)
    p=(-1,)+(0,)*(n-1)+(1,)
    for d in range(1,n):
        if n%d==0:p=div_exact(p,cyclotomic(d))
    return p

def reduce_root(coeff,n):
    """Canonical integer polynomial modulo the monic nth cyclotomic."""
    a=list(coeff);p=cyclotomic(n);d=len(p)-1
    for j in reversed(range(d,len(a))):
        v=a[j]
        if v:
            for k,w in enumerate(p):a[j-d+k]-=v*w
    return tuple(a[:d]+[0]*max(0,d-len(a)))

def occupations(q):
    if len(q)<2 or any(type(x) is not int or x<0 for x in q):raise ValueError("invalid occupations")
    return tuple(i for i,v in enumerate(q) for _ in range(v))

def permanent_dp(n,ins,outs):
    """Subset dynamic expansion in integer cyclic group ring."""
    if len(ins)!=len(outs):raise ValueError("photon count mismatch")
    k=len(ins)
    if k>16:raise ValueError("subset capacity cap")
    states={0:[1]+[0]*(n-1)}
    for row in outs:
        nxt={}
        for mask,a in states.items():
            for j,col in enumerate(ins):
                if mask>>j&1:continue
                dst=nxt.setdefault(mask|(1<<j),[0]*n);shift=(row*col)%n
                for e,v in enumerate(a):
                    if v:dst[(e+shift)%n]+=v
        states=nxt
    return reduce_root(states[(1<<k)-1],n)

def permanent_reference(n,ins,outs):
    """Independent factorial-time labelled photon assignments."""
    if len(ins)!=len(outs) or len(ins)>8:raise ValueError("reference cap")
    a=[0]*n
    for p in permutations(ins):a[sum(i*j for i,j in zip(p,outs))%n]+=1
    return reduce_root(a,n)

def period(inputs):
    """Smallest cyclic translation preserving the full input occupation."""
    n=len(inputs)
    return next(t for t in range(1,n+1) if all(inputs[j]==inputs[(j+t)%n] for j in range(n)))

def crt_index(j,a,b):
    if min(a,b)<2 or gcd(a,b)!=1:raise ValueError("coprime nontrivial factors required")
    return j%a,j%b
def crt_exponent(j,k,a,b):
    """Exact exponent modulo N in product of two Fourier factors."""
    ja,jb=crt_index(j,a,b);ka,kb=crt_index(k,a,b)
    return (b*pow(b,-1,a)*ja*ka+a*pow(a,-1,b)*jb*kb)%(a*b)

class Fourier:
    def __init__(self,inputs):
        self.ins=occupations(inputs);self.inputs=tuple(inputs);self.n=len(inputs)
        self.t=period(inputs);self.order=self.n//self.t
        self.zero=(0,)*(len(cyclotomic(self.n))-1)
    def coefficient(self,q,use_filter=True):
        if len(q)!=self.n:raise ValueError("mode count mismatch")
        outs=occupations(q)
        if len(outs)!=len(self.ins):raise ValueError("photon count mismatch")
        if use_filter and (self.t*sum(outs))%self.n:return self.zero
        return permanent_dp(self.n,self.ins,outs)
    def suppressed(self,q):
        if len(q)!=self.n:raise ValueError("mode count mismatch")
        out=occupations(q)
        if len(out)!=len(self.ins):raise ValueError("photon count mismatch")
        return (self.t*sum(out))%self.n!=0
    def prime_residue_constraints(self,q):
        """Independent prime-power congruences implied by translation subgroup."""
        if len(q)!=self.n:raise ValueError("mode count mismatch")
        out=occupations(q)
        if len(out)!=len(self.ins):raise ValueError("photon count mismatch")
        return tuple((p**e,sum(k% (p**e) for k in out)%(p**e)) for p,e in factorization(self.order)) if self.order>1 else ()
    def normalization_square(self,q):
        """Permanent numerator / sqrt(n^N * input! * output!)."""
        return self.n**len(self.ins)*prod(factorial(x) for x in self.inputs)*prod(factorial(x) for x in q)
def compositions(k,n):
    if n==1:yield (k,);return
    for x in range(k+1):
        for r in compositions(k-x,n-1):yield (x,)+r
def orbit_input(n,order):
    if n%order or order<1:raise ValueError("order must divide n")
    return tuple(int(i%(n//order)==0) for i in range(n))
