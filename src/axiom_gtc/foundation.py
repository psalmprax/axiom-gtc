"""Bounded representation planning and checkable certificates; not general ETG/ATG."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from .bounds import MAX_ENTRIES, bounded_items, budget, exact
from .tensor import Tensor
from .sparse import SparseTensor, _contract_arguments
from .core import _shape, _prime
from .modular import _det


def as_sparse(t):
    if type(t) is SparseTensor:
        return t
    if type(t) is not Tensor:
        raise TypeError('exact tensor required')
    def entries():
        for flat,x in enumerate(t.data):
            if x:
                ix=[]
                for n in reversed(t.shape):
                    flat,r=divmod(flat,n); ix.append(r)
                yield tuple(reversed(ix)),x
    return SparseTensor(t.shape,entries())


def as_dense(t):
    if type(t) is Tensor:
        return t
    if type(t) is not SparseTensor or prod(t.shape)>MAX_ENTRIES:
        raise ValueError('dense conversion entry limit')
    values=[0]*prod(t.shape)
    for ix,x in t.entries:
        offset=0
        for i,n in zip(ix,t.shape): offset=offset*n+i
        values[offset]=x
    return Tensor(t.shape,values)


@dataclass(frozen=True)
class RepresentationPlan:
    backend: str
    dense_products: int
    sparse_products: int
    output_shape: tuple


def representation_plan(a,b,axes_a,axes_b,*,max_multiplications=1_000_000,max_output_entries=MAX_ENTRIES):
    """Use exact matching-product counts; no runtime/byte optimality claim."""
    sa,sb=as_sparse(a),as_sparse(b)
    aa,ba,_,_,shape,work,cap=_contract_arguments(sa,sb,axes_a,axes_b,max_multiplications,max_output_entries)
    dense=prod(shape)*prod(sa.shape[i] for i in aa)
    left=Counter(tuple(ix[i] for i in aa) for ix,_ in sa.entries)
    right=Counter(tuple(ix[i] for i in ba) for ix,_ in sb.entries)
    sparse=sum(v*right[k] for k,v in left.items())
    dense_ok=prod(sa.shape)<=MAX_ENTRIES and prod(sb.shape)<=MAX_ENTRIES and prod(shape)<=cap and dense<=work
    sparse_ok=sparse<=work
    if not dense_ok and not sparse_ok:
        raise ValueError('no representation within product budget')
    choice='dense' if dense_ok and (not sparse_ok or dense<=sparse) else 'sparse'
    return RepresentationPlan(choice,dense,sparse,shape)


def adaptive_contract(engine,a,b,axes_a,axes_b,*,max_multiplications=1_000_000,max_output_entries=MAX_ENTRIES):
    """Return canonical sparse result and plan. Never silently retry on failure."""
    aa,ba=tuple(bounded_items(axes_a,16)),tuple(bounded_items(axes_b,16))
    sa,sb=as_sparse(a),as_sparse(b)
    plan=representation_plan(sa,sb,aa,ba,max_multiplications=max_multiplications,max_output_entries=max_output_entries)
    if plan.backend=='dense':
        result=as_sparse(engine.contract(as_dense(a),as_dense(b),aa,ba,max_multiplications=max_multiplications))
    else:
        result=engine.contract_sparse(sa,sb,aa,ba,max_multiplications=max_multiplications,max_output_entries=max_output_entries)
    if result.shape!=plan.output_shape:
        raise ArithmeticError('representation result shape mismatch')
    return result,plan


def verify_smith(matrix,certificate,*,max_operations=1_000_000):
    """Verify bounded integer D=UAV, unimodularity and divisible diagonal."""
    m,n=_shape(matrix)
    if max(m,n)>32 or m*m*n+m*n*n+m**3+n**3>budget(max_operations):
        raise ValueError('certificate verification budget exceeded')
    d,u,v=certificate
    if _shape(d)!=(m,n) or _shape(u)!=(m,m) or _shape(v)!=(n,n): return False
    for a in (matrix,d,u,v):
        for row in a:
            for x in row:
                if type(x) is not int: return False
                exact(x)
    diagonal=[d[i][i] for i in range(min(m,n))]
    if any(x<0 for x in diagonal) or any(x for i,row in enumerate(d) for j,x in enumerate(row) if i!=j): return False
    if any((y%x if x else y) for x,y in zip(diagonal,diagonal[1:])): return False
    if abs(_det(u))!=1 or abs(_det(v))!=1: return False
    def mul(a,b):
        cols=tuple(zip(*b)); out=[]
        for row in a:
            dst=[]
            for col in cols:
                total=0
                for x,y in zip(row,col): total=exact(total+exact(x*y))
                dst.append(total)
            out.append(tuple(dst))
        return tuple(out)
    return mul(mul(u,matrix),v)==tuple(map(tuple,d))


def refine_padic(engine,source,p,precision,previous=None):
    """Re-evaluate an exact rational source, never invent digits from a ball."""
    exact(source)
    if previous is not None:
        if len(previous)!=4 or previous[0]!=p or precision<previous[2]:
            raise ValueError('invalid refinement request')
        if tuple(previous)!=engine.padic_ball(source,p,previous[2]):
            raise ValueError('source inconsistent with previous ball')
    return engine.padic_ball(source,p,precision)


def mean_width_bounds(points):
    """Certified coarse bounds for E directional width on the unit sphere.

    Coordinate-extreme segments lower bound the hull; the bounding box
    upper bounds it. c_d=E|U_1|, c_1=1, c_2=2/pi, c_(d+2)=d/(d+1)c_d.
    """
    pts=bounded_items(points,4096)
    if not pts: raise ValueError('require sites')
    rows=[tuple(bounded_items(p,16)) for p in pts]
    d=len(rows[0])
    if not d or any(len(row)!=d for row in rows): raise ValueError('invalid site dimensions')
    ranges=[]
    for col in zip(*rows):
        col=tuple(Fraction(exact(x)) for x in col)
        ranges.append(exact(max(col)-min(col)))
    lo,hi=(Fraction(1),Fraction(1)) if d%2 else (Fraction(7,11),Fraction(2,3))
    for k in range(1 if d%2 else 2,d,2):
        lo*=Fraction(k,k+1); hi*=Fraction(k,k+1)
    return lo*max(ranges),hi*sum(ranges)


def rational_product_formula(engine,value,primes):
    """Verify supplied complete prime support; NOT adelic tensor comparison."""
    q=Fraction(exact(value))
    if not q: raise ValueError('nonzero rational required')
    ps=bounded_items(primes,128)
    if len(set(ps))!=len(ps): raise ValueError('duplicate prime')
    a,b=abs(q.numerator),q.denominator
    product=abs(q)
    for p in ps:
        _prime(p)
        while a%p==0: a//=p
        while b%p==0: b//=p
        product*=engine.padic_abs(q,p)
    if a!=1 or b!=1: raise ValueError('incomplete prime support')
    return product==1


@dataclass(frozen=True)
class ArithmeticPlan:
    domain: str
    absolute_bound: int
    moduli: tuple
    products: int


def integer_dot(engine,a,b,*,domain='auto',max_multiplications=1_000_000):
    """Native exact or modular dot, with certified signed CRT reconstruction.

    Auto uses a conservative size heuristic, not a measured cost model.
    Count scalar products across residue domains, not conversion/CRT work.
    """
    from .bounds import MAX_BITS
    a,b=tuple(bounded_items(a,MAX_ENTRIES)),tuple(bounded_items(b,MAX_ENTRIES))
    if not a or len(a)!=len(b) or any(type(x) is not int for x in a+b):
        raise ValueError('equal nonempty integer vectors required')
    for x in a+b: exact(x)
    cap=budget(max_multiplications)
    bound=len(a)*max(map(abs,a))*max(map(abs,b))
    if bound.bit_length()>MAX_BITS: raise ValueError('dot bound exceeds coefficient limit')
    if domain not in ('auto','direct','modular'): raise ValueError('invalid arithmetic domain')
    automatic=domain=='auto'
    if automatic: domain='modular' if 512<bound.bit_length()<3800 else 'direct'
    def dot(x,y):
        return int(engine.contract(Tensor((len(x),),x),Tensor((len(y),),y),[0],[0],max_multiplications=len(x)).data[0])
    if domain=='direct':
        if len(a)>cap: raise ValueError('dot work budget exceeded')
        return dot(a,b),ArithmeticPlan(domain,bound,(),len(a))
    moduli=[]; m=1
    for p in (2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53):
        q=p
        while (q*p).bit_length()<=240: q*=p
        if (m*q).bit_length()>MAX_BITS: break
        moduli.append(q);m*=q
        if m>2*bound: break
    if m<=2*bound or len(a)*len(moduli)>cap:
        if automatic and len(a)<=cap:
            return dot(a,b),ArithmeticPlan('direct',bound,(),len(a))
        raise ValueError('insufficient certified modulus or modular dot budget')
    residues=[dot(tuple(x%q for x in a),tuple(y%q for y in b))%q for q in moduli]
    result=engine.crt_recover(residues,moduli,-bound,bound)
    return result,ArithmeticPlan(domain,bound,tuple(moduli),len(a)*len(moduli))
