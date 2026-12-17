"""Bounded exact rational-function cancellation with original-domain guards.

The certificate is a common polynomial factor, not a heuristic equality
claim. Verification uses independent sparse multiplication. The original
denominator remains a nonzero guard after simplification.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import gcd,lcm,prod
from .polynomial import SparsePolynomial

def _valid(p):
    return type(p) is SparsePolynomial and p.variables<=8 and len(p.terms)<=512 and all(sum(e)<=32 and c.bit_length()<=256 for e,c in p.terms)
def _make(n,d):return SparsePolynomial(n,tuple(sorted((e,c) for e,c in d.items() if c)))
def _product(a,b):
    if not _valid(a) or not _valid(b) or a.variables!=b.variables:raise ValueError('rational proof budget')
    d={}
    for e,c in a.terms:
        for f,v in b.terms:
            k=tuple(x+y for x,y in zip(e,f));d[k]=d.get(k,0)+c*v
            if len(d)>4096:raise ValueError('proof term budget')
    return _make(a.variables,d)
def _divide(a,b):
    """Integer exact long division, bounded lexicographic monomial order."""
    if not b.terms:return None
    n=a.variables;rem=dict(a.terms);out={};e,c=b.terms[-1]
    for _ in range(1024):
        if not rem:return _make(n,out)
        f,v=max(rem.items());k=tuple(x-y for x,y in zip(f,e))
        if min(k)<0 or v%c:return None
        q=v//c;out[k]=out.get(k,0)+q
        for g,z in b.terms:
            j=tuple(x+y for x,y in zip(g,k));rem[j]=rem.get(j,0)-q*z
            if not rem[j]:del rem[j]
        if len(rem)>512 or len(out)>512 or any(abs(z).bit_length()>256 for z in rem.values()) or abs(q).bit_length()>256:return None
    return None

def _univariate_gcd(a,b):
    def divrem(x,y):
        x=dict(x);e=max(y);c=y[e]
        while x and max(x)>=e:
            f=max(x);q=x[f]/c;k=f-e
            for j,v in y.items():
                t=j+k;x[t]=x.get(t,Fraction(0))-q*v
                if not x[t]:del x[t]
            if any(max(z.numerator.bit_length(),z.denominator.bit_length())>512 for z in x.values()):raise ValueError('gcd coefficient budget')
        return x
    x={e[0]:Fraction(c) for e,c in a.terms};y={e[0]:Fraction(c) for e,c in b.terms}
    try:
        for _ in range(34):
            if not y:break
            x,y=y,divrem(x,y)
        else:return None
        if not x:return None
        scale=lcm(*(c.denominator for c in x.values()))
        z={e:int(c*scale) for e,c in x.items()};g=gcd(*z.values()) or 1
        if z[max(z)]<0:g=-g
        p=_make(1,{(e,):v//g for e,v in z.items()})
        return p if _valid(p) else None
    except ValueError:return None

@dataclass(frozen=True)
class RationalRewrite:
    numerator:SparsePolynomial
    denominator:SparsePolynomial
    factor:SparsePolynomial
    guard:SparsePolynomial
    def verify(self,original_numerator,original_denominator):
        if not all(_valid(p) for p in (self.numerator,self.denominator,self.factor,self.guard,original_numerator,original_denominator)) or not self.factor.terms or not self.denominator.terms or not original_denominator.terms or self.guard!=original_denominator:return False
        if len({p.variables for p in (self.numerator,self.denominator,self.factor,self.guard,original_numerator,original_denominator)})!=1:return False
        try:return _product(self.numerator,self.factor)==original_numerator and _product(self.denominator,self.factor)==original_denominator
        except ValueError:return False
    def evaluate(self,x):
        if type(x) not in (tuple,list) or len(x)!=self.guard.variables or any(type(v) not in (int,Fraction) or max(Fraction(v).numerator.bit_length(),Fraction(v).denominator.bit_length())>32 for v in x):raise ValueError('rational input')
        def val(p):return sum((Fraction(c)*prod(Fraction(v)**k for v,k in zip(x,e)) for e,c in p.terms),Fraction(0))
        if not val(self.guard):raise ZeroDivisionError('original denominator vanishes')
        return val(self.numerator)/val(self.denominator)

def simplify_rational(a,b):
    if not _valid(a) or not _valid(b) or a.variables!=b.variables or not b.terms:raise ValueError('rational domain')
    n=a.variables;one=_make(n,{(0,)*n:1})
    candidates=[one,b]
    if a.terms:candidates.append(a)
    terms=a.terms+b.terms
    monomial=tuple(min(e[i] for e,c in terms) for i in range(n));g=gcd(*(c for e,c in terms)) or 1
    common=_make(n,{monomial:g});candidates.append(common)
    if n==1:
        p=_univariate_gcd(a,b)
        if p is not None:
            candidates.append(p)
            try:candidates.append(_product(p,_make(n,{(0,):g})))
            except ValueError:pass
    valid=[]
    for factor in candidates:
        if not _valid(factor) or not factor.terms:continue
        u,v=_divide(a,factor),_divide(b,factor)
        if u is None or v is None:continue
        cert=RationalRewrite(u,v,factor,b)
        if cert.verify(a,b):valid.append(cert)
    if not valid:raise RuntimeError('identity proof failed')
    def cost(c):
        return sum(1+sum(e)+abs(v).bit_length() for p in (c.numerator,c.denominator) for e,v in p.terms)
    return min(valid,key=cost)

def equal_on_common_domain(a,b,c,d):
    """Exact cross-multiplication identity, only where both denominators are nonzero."""
    if not all(_valid(p) for p in (a,b,c,d)) or len({p.variables for p in (a,b,c,d)})!=1 or not b.terms or not d.terms:raise ValueError('rational identity domain')
    return _product(a,d)==_product(c,b)
