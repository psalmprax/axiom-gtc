"""Exact bounded CSS geometry portfolio and extraction graph census."""
from itertools import combinations
from .sparse_geometry_qec import css_from_rows,span_basis,reduce_word

def certificate(n,sx,sz):
    code=css_from_rows(n,sx,sz)
    # Independent exhaustive enumeration of all small Pauli supports by type.
    if n>15:raise ValueError("bounded exact enumeration n<=15")
    bx,bz=span_basis(sx),span_basis(sz)
    if any((x&z).bit_count()&1 for x in sx for z in sz):raise ValueError("commutation")
    k=n-len(bx)-len(bz)
    distances=[];witnesses=[]
    for checks,stabs in ((sz,bx),(sx,bz)):
        witness=min((p for p in range(1,1<<n) if
                     not any((p&r).bit_count()&1 for r in checks) and reduce_word(p,stabs)),
                    key=lambda v:(v.bit_count(),v))
        distances.append(witness.bit_count());witnesses.append(witness)
    return dict(n=n,k=k,dx=distances[0],dz=distances[1],witnesses=witnesses,
                sx=list(sx),sz=list(sz),check_weights=[x.bit_count() for x in (*sx,*sz)],
                data_degrees=[sum(bool(x>>i&1) for x in (*sx,*sz)) for i in range(n)],
                exact_vectors_examined=2*((1<<n)-1))


def steane():
    rows=(0b1010101,0b1100110,0b1111000)
    return certificate(7,rows,rows)


def independent_bases(rows):
    """All unordered independent bases of a fixed small stabilizer span."""
    r=len(rows)
    if not 1<=r<=4 or len(span_basis(rows))!=r:raise ValueError("rank outside bounded domain")
    vals=[]
    for mask in range(1,1<<r):
        v=0
        for i,row in enumerate(rows):
            if mask>>i&1:v^=row
        vals.append(v)
    bases=[list(x) for x in combinations(sorted(vals),r) if len(span_basis(x))==r]
    return bases


def basis_frontier(n,sx,sz):
    """Joint geometry census, rank-preserving basis alternatives, min-degree
    and check-interaction objective. No assertion of physical fault tolerance.
    """
    X,Z=independent_bases(sx),independent_bases(sz)
    best={};count=0
    # Keep one representative for each number of edges and peak degree.
    for a in X:
        ax=[sum(bool(s>>i&1) for s in a) for i in range(n)]
        wx=sum(s.bit_count() for s in a)
        for b in Z:
            count+=1
            deg=max(ax[i]+sum(bool(s>>i&1) for s in b) for i in range(n))
            key=(wx+sum(s.bit_count() for s in b),max(deg,max(x.bit_count() for x in (*a,*b))))
            if key not in best:best[key]=(a,b)
    front=[]
    for key,(a,b) in sorted(best.items()):
        if not any(k!=key and k[0]<=key[0] and k[1]<=key[1] for k in best):
            c=certificate(n,a,b);c.update(edges=key[0],peak_degree=key[1]);front.append(c)
    return dict(bases_x=len(X),bases_z=len(Z),combinations=count,frontier=front)
