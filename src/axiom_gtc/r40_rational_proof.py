"""Exact rational-function calculus with algebraic domain certificates."""
from fractions import Fraction as F
from functools import lru_cache
import itertools

Z=(F(0),);O=(F(1),);X=(F(0),F(1))
def trim(a):
    a=tuple(map(F,a))
    while len(a)>1 and not a[-1]:a=a[:-1]
    return a or Z
def add(a,b):return trim((a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b))))
def neg(a):return trim(-x for x in a)
def sub(a,b):return add(a,neg(b))
def scale(a,c):return trim(x*c for x in a)
def mul(a,b):
    v=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):v[i+j]+=x*y
    return trim(v)
def divmodp(a,b):
    if b==Z:raise ZeroDivisionError
    r=list(a);q=[F(0)]*max(1,len(a)-len(b)+1)
    while len(r)>=len(b) and any(r):
        d=len(r)-len(b);v=r[-1]/b[-1];q[d]=v
        for j,x in enumerate(b):r[d+j]-=v*x
        while len(r)>1 and not r[-1]:r.pop()
    return trim(q),trim(r)
def exactdiv(a,b):
    q,r=divmodp(a,b)
    if r!=Z:raise ArithmeticError('not exactly divisible')
    return q
def monic(a):return a if a==Z else scale(a,1/a[-1])
def gcd(a,b):
    while b!=Z:a,b=b,divmodp(a,b)[1]
    return monic(a)
def deriv(a):return trim(i*x for i,x in enumerate(a) if i)
def radical(a):
    if a==Z:return Z
    return monic(exactdiv(a,gcd(a,deriv(a))))
def peval(a,x):
    r=F(0)
    for v in reversed(a):r=r*x+v
    return r
def reduced(n,d,e):
    if d==Z or e==Z:return Z,O,Z
    g=gcd(n,d);n=exactdiv(n,g);d=exactdiv(d,g);fac=1/d[-1]
    return scale(n,fac),scale(d,fac),radical(e)
@lru_cache(maxsize=16384)
def rational_form(e):
    op=e[0]
    if op=='x':return X,O,O
    if op=='c':return (F(e[1]),),O,O
    n,d,h=rational_form(e[1])
    if h==Z:return Z,O,Z
    if op=='D':return reduced(sub(mul(deriv(n),d),mul(n,deriv(d))),mul(d,d),h)
    a,b,k=rational_form(e[2]);ex=mul(h,k)
    if k==Z:return Z,O,Z
    if op=='p':return reduced(add(mul(n,b),mul(a,d)),mul(d,b),ex)
    if op=='s':return reduced(sub(mul(n,b),mul(a,d)),mul(d,b),ex)
    if op=='m':return reduced(mul(n,a),mul(d,b),ex)
    if op=='d':return reduced(mul(n,b),mul(d,a),mul(ex,a))
    raise ValueError(op)

def nodes(e):
    if e[0] in ('x','c'):return (e,)
    if e[0]=='D':return tuple(dict.fromkeys((*nodes(e[1]),e)))
    return tuple(dict.fromkeys((*nodes(e[1]),*nodes(e[2]),e)))
def cost(e):return sum(2 if x[0]=='D' else int(x[0] not in ('x','c')) for x in nodes(e))

@lru_cache(maxsize=16384)
def sympy_form(e):
    """Independent SymPy arithmetic and root-exclusion construction."""
    import sympy as s
    x=s.Symbol('x')
    @lru_cache(None)
    def visit(t):
        op=t[0]
        if op=='x':return x,s.Integer(1)
        if op=='c':return s.Rational(t[1]),s.Integer(1)
        a,h=visit(t[1])
        if h==0:return s.Integer(0),s.Integer(0)
        if op=='D':return s.cancel(s.diff(a,x)),h
        b,k=visit(t[2]);dom=h*k
        if k==0:return s.Integer(0),s.Integer(0)
        if op=='p':v=a+b
        elif op=='s':v=a-b
        elif op=='m':v=a*b
        elif op=='d':
            num,_=s.fraction(s.cancel(b))
            if num==0:return s.Integer(0),s.Integer(0)
            dom*=num;v=a/b
        else:raise ValueError(op)
        return s.cancel(v),s.Poly(dom,x,domain=s.QQ).sqf_part().monic().as_expr()
    v,h=visit(e)
    if h==0:return Z,O,Z
    n,d=s.fraction(s.cancel(v));dn=s.Poly(d,x,domain=s.QQ).LC()
    def tup(p):return trim(reversed([F(str(c)) for c in s.Poly(p,x,domain=s.QQ).all_coeffs()]))
    return tup(n/dn),tup(d/dn),tup(s.Poly(h,x,domain=s.QQ).sqf_part().monic().as_expr())

def invmod(a,f):
    r0,r1=f,divmodp(a,f)[1];t0,t1=Z,O
    while r1!=Z:
        q,r=divmodp(r0,r1);r0,r1=r1,r;t0,t1=t1,sub(t0,mul(q,t1))
    if len(r0)!=1 or not r0[0]:raise ZeroDivisionError
    return divmodp(scale(t0,1/r0[0]),f)[1]

def witness_field(w):
    if w[0]=='int':return (F(-w[1]),F(1))
    if w[0]=='alg':return tuple(map(F,w[1]))
    raise ValueError(w)

def witness_signatures(expressions,witness,stats=None):
    """Exact partial Taylor jets over a rational/algebraic residue field.

    All expressions share one point-local cache. No canonical proof
    forms or test truth labels are used by this witness evaluator.
    """
    f=witness_field(witness)
    mod=lambda a:divmodp(a,f)[1]
    plus=lambda a,b:mod(add(a,b));minus=lambda a,b:mod(sub(a,b));times=lambda a,b:mod(mul(a,b))
    @lru_cache(None)
    def jet(e,n):
        op=e[0]
        if op=='x':return (mod(X),)+(O,)+(Z,)*max(0,n-1) if n else (mod(X),)
        if op=='c':return (mod((F(e[1]),)),)+(Z,)*n
        if op=='D':
            a=jet(e[1],n+1)
            return None if a is None else tuple(mod(scale(a[i+1],i+1)) for i in range(n+1))
        a=jet(e[1],n);b=jet(e[2],n)
        if a is None or b is None:return None
        if op=='p':return tuple(plus(x,y) for x,y in zip(a,b))
        if op=='s':return tuple(minus(x,y) for x,y in zip(a,b))
        if op=='m':
            result=[]
            for i in range(n+1):
                v=Z
                for j in range(i+1):v=plus(v,times(a[j],b[i-j]))
                result.append(v)
            return tuple(result)
        if op=='d':
            if b[0]==Z:return None
            inv=invmod(b[0],f);out=[]
            for i in range(n+1):
                v=a[i]
                for j in range(1,i+1):v=minus(v,times(b[j],out[i-j]))
                out.append(times(v,inv))
            return tuple(out)
        raise ValueError(op)
    out=[]
    for e in expressions:
        r=jet(e,0);out.append(('undefined',) if r is None else ('value',*map(str,r[0])))
    if stats is not None:
        c=jet.cache_info();stats.update(cache_hits=c.hits,cache_misses=c.misses)
    return out

def rational_verify(e,c):
    a=rational_form(e);b=rational_form(c)
    assert a==sympy_form(e) and b==sympy_form(c)
    proof={'original':[[str(v) for v in p] for p in a],'candidate':[[str(v) for v in p] for p in b],'domain_equal':a[2]==b[2]}
    if a==b:return True,None,proof
    # Domain discrepancy: use exact algebraic factor witness, or an
    # integer outside the nonempty exclusion set when one domain is empty.
    if a[2]!=b[2]:
        if a[2]==Z or b[2]==Z:
            q=b[2] if a[2]==Z else a[2];i=next(i for i in range(len(q)+1) if peval(q,F(i))!=0);w=('int',i)
        else:
            import sympy as s
            x=s.Symbol('x');g=gcd(a[2],b[2]);q=exactdiv(a[2],g)
            if q==O:q=exactdiv(b[2],g)
            fac=s.factor_list(sum(s.Rational(v.numerator,v.denominator)*x**i for i,v in enumerate(q)))[1][0][0]
            p=s.Poly(fac,x,domain=s.QQ).monic();w=('alg',tuple(str(c) for c in reversed(p.all_coeffs())))
    else:
        d=sub(mul(a[0],b[1]),mul(b[0],a[1]));h=a[2]
        i=next(i for i in range(len(d)+len(h)+1) if peval(d,F(i))!=0 and peval(h,F(i))!=0);w=('int',i)
    u,v=witness_signatures([e,c],w);assert u!=v
    return False,(w,u),proof

def typed_search(candidates,scores,costs,verify,witness_values,budget,monotone=True):
    """R39-style exact incumbent search generalized to partial typed values."""
    if budget<1:raise ValueError('invalid budget')
    live=set(range(len(candidates)));order=sorted(live,key=lambda i:(scores[i],costs[i],i));inc=None;checks=[];evals=0
    for _ in range(budget):
        i=next((i for i in order if i in live),None) if inc is None else min((i for i in live if costs[i]<costs[inc]),key=lambda j:(costs[j],scores[j],j),default=None)
        if i is None:break
        ok,ce,certificate=verify(i);live.remove(i)
        if ok:
            inc=i
            if monotone:live={j for j in live if costs[j]<costs[i]}
            checks.append({'candidate':i,'accepted':True,'remaining_cheaper':len(live),'certificate':certificate})
            if not monotone:break
        else:
            w,expected=ce;ids=sorted(live) if monotone else []
            vals=witness_values(ids,w);assert len(vals)==len(ids)
            bad=[j for j,v in zip(ids,vals) if v!=expected];live.difference_update(bad);evals+=len(ids)
            checks.append({'candidate':i,'accepted':False,'witness':w,'expected':expected,'sieved':len(bad),'remaining':len(live),'domain_equal':certificate['domain_equal']})
    return {'accepted':inc,'checks':checks,'witness_evaluations':evals,'pool_minimum':bool(monotone and inc is not None and not any(costs[i]<costs[inc] for i in live))}
