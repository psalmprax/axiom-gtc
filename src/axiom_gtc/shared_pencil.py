"""Finite shared-query Fourier pencil from the binary label geometry.

Four labels (length two, q=2), two Gram directions, three queries,
one auxiliary axis in each half, one digit per axis. This verifies
endpoint sharing, not the paper's large-parameter recursion or savings.
"""
from fractions import Fraction

P=998244353
D=4
N=1<<(2*D)
INV2=pow(2,P-2,P)
LABELS=((0,0),(0,1),(1,0),(1,1))
PARITY=tuple((a+b)%2 for a,b in LABELS)
# p(distance)=1-distance/2=(number of equal coordinates)/2.
CHARGED=tuple((tuple(i for i,v in enumerate(LABELS) if v[k]==a),Fraction(1,2)) for k in range(2) for a in range(2))
FREE=tuple((i,j,Fraction(-1,2)) for i in range(4) for j in range(4) if PARITY[i]!=PARITY[j])


def _check(rows,weights):
    if len(rows)!=4 or any(len(row)!=N for row in rows):raise ValueError('require four 256-entry rows')
    if any(type(x) is not int or not 0<=x<P for row in rows for x in row):raise ValueError('require canonical field residues')
    if len(weights)!=3 or any(type(x) is not int or not 0<=x<P for x in weights):raise ValueError('require three field weights')


def _pair(row,j):
    # K_j(s,t;x,y)=1/2*(-1)^((x-s)(t-y)). Apply on both bits.
    a=1<<j;b=1<<(D+j);out=[0]*N
    for i in range(N):
        if i&(a|b):continue
        u,v,w,z=row[i],row[i|a],row[i|b],row[i|a|b]
        out[i]=(u+v+w-z)*INV2%P
        out[i|a]=(u+v-w+z)*INV2%P
        out[i|b]=(u-v+w+z)*INV2%P
        out[i|a|b]=(-u+v+w+z)*INV2%P
    return out


def _exchange(row,j):
    """Swap active distinguished and auxiliary bits in both halves."""
    out=[0]*N
    for i,v in enumerate(row):
        delta=((i>>j)^(i>>3))&1
        delta2=((i>>(D+j))^(i>>(D+3)))&1
        k=i^(delta<<j)^(delta<<3)^(delta2<<(D+j))^(delta2<<(D+3))
        out[k]=v
    return out


def _weight(q):return q.numerator*pow(q.denominator,P-2,P)%P


def shared_pencil(rows,weights):
    """Return exact pencil outputs and actual finite pair-transform counts.

    Charged rectangles apply common-coordinate kernel for each query.
    Free rectangles have orthogonal source/destination Gram directions:
    source auxiliary transform is shared over all three queries, swap
    the two common axes, and apply one destination auxiliary transform.
    """
    _check(rows,weights)
    out=[[0]*N for _ in LABELS];calls=0
    for side,w in CHARGED:
        scale=_weight(w)
        for j,c in enumerate(weights):
            if not c:continue
            source=[0]*N
            for i in side:
                row=_exchange(rows[i],j) if PARITY[i] else rows[i]
                source=[(x+y)%P for x,y in zip(source,row)]
            result=_pair(_pair(source,j),3);calls+=2
            for i in side:
                row=_exchange(result,j) if PARITY[i] else result
                out[i]=[(x+scale*c*y)%P for x,y in zip(out[i],row)]
    # Endpoint pretransforms on auxiliary axis, shared by every query.
    pre=[_pair(row,3) for row in rows];calls+=4
    routed=[[0]*N for _ in LABELS]
    for i,dest,w in FREE:
        scale=_weight(w)
        for j,c in enumerate(weights):
            if not c:continue
            row=_exchange(pre[i],j)
            routed[dest]=[(x+scale*c*y)%P for x,y in zip(routed[dest],row)]
    for i,row in enumerate(routed):
        y=_pair(row,3);calls+=1
        out[i]=[(a+b)%P for a,b in zip(out[i],y)]
    return out,{'routed_pair_calls':calls,'direct_pair_calls':8*sum(c!=0 for c in weights),'shared_free_endpoint_calls':8}


def _walsh(row,inverse=False):
    a=list(row);step=1
    while step<N:
        for i in range(0,N,2*step):
            for j in range(i,i+step):
                x,y=a[j],a[j+step];a[j]=(x+y)%P;a[j+step]=(x-y)%P
        step*=2
    return [v*pow(N,P-2,P)%P for v in a] if inverse else a


def reference_pencil(rows,weights):
    """Independent spectral multiplier reference, not the routing schedule."""
    _check(rows,weights)
    multipliers=[sum(c*(-1 if (((i>>j)&(i>>(D+j))&1)^((i>>3)&(i>>(D+3))&1)) else 1) for j,c in enumerate(weights))%P for i in range(N)]
    return [_walsh([x*y%P for x,y in zip(_walsh(row),multipliers)],True) for row in rows]
