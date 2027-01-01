"""Systematic CSS discovery over canonical labeled subspaces, not a basis-only search."""
from itertools import combinations
from .sparse_geometry_qec import span_basis,reduce_word,independent_rows,syndrome_columns
from .hardware_css_geometry import certificate

SIZES=(7,9,11,13)

def size(n):
    if type(n)is not int or n not in SIZES:raise ValueError("CSS domain")
    r=(n-1)//2
    return 1<<(r*(r+2))

def domain():
    return sum(size(n) for n in SIZES)

def global_rank(n,local):
    if type(local)is not int or not 0<=local<size(n):raise ValueError("local rank")
    return sum(size(k) for k in SIZES if k<n)+local

def inverse_rank(rank):
    if type(rank)is not int or not 0<=rank<domain():raise ValueError("global rank")
    for n in SIZES:
        if rank<size(n):return n,rank
        rank-=size(n)
    raise AssertionError("unreachable")

def systematic(n,rank):
    """Hx=[I|A], Hz=[BA^T|B], B=[I|b]; unique labeled check spans."""
    if type(rank)is not int or not 0<=rank<size(n):raise ValueError("CSS rank")
    r=(n-1)//2;w=r+1
    a=[(rank>>(i*w))&((1<<w)-1) for i in range(r)]
    b=rank>>(r*w)
    x=tuple((1<<i)|(v<<r) for i,v in enumerate(a))
    z=[]
    for i in range(r):
        row=(1<<i)|(((b>>i)&1)<<r)
        first=sum(((row&v).bit_count()&1)<<j for j,v in enumerate(a))
        z.append(first|(row<<r))
    return x,tuple(z)

def low_weight(stabilizers,checks,n):
    """Find a nontrivial logical of weight <=2 or prove none by quotient collisions."""
    basis=span_basis(stabilizers);seen={0:0}
    for i,s in enumerate(syndrome_columns(checks,n)):
        v=1<<i
        if s in seen:
            w=v^seen[s]
            if reduce_word(w,basis):return w
        else:seen[s]=v
    return None

def minimum_basis(rows):
    # Greedy minimum total weight basis of the vector matroid.
    span=[0]
    for r in rows:span += [v^r for v in span]
    return independent_rows(span[1:])

def geometry(n,x,z):
    return (sum(v.bit_count() for v in (*x,*z)),
            max(max(v.bit_count() for v in (*x,*z)),max(sum((v>>i)&1 for v in (*x,*z)) for i in range(n))))

def screen(n,rank):
    x,z=systematic(n,rank)
    if low_weight(x,z,n) is not None or low_weight(z,x,n) is not None:return None
    x,z=minimum_basis(x),minimum_basis(z)
    edges,degree=geometry(n,x,z)
    return dict(n=n,rank=rank,sx=list(x),sz=list(z),edges=edges,degree=degree)

def certify(candidate):
    n=candidate["n"];x,z=systematic(n,candidate["rank"])
    a,b=candidate["sx"],candidate["sz"]
    if tuple(a)!=minimum_basis(x) or tuple(b)!=minimum_basis(z) or geometry(n,a,b)!=(candidate["edges"],candidate["degree"]):
        raise ValueError("candidate census")
    c=certificate(n,a,b)
    if c["k"]!=1 or min(c["dx"],c["dz"])<3:raise ValueError("candidate distance")
    return {**candidate,**c}
