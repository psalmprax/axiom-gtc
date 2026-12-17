"""Finite certificates from the November 24 Fourier construction.

Small binary cases of the count predictor/Hermite repair and geometric
rectangle identity. These replay finite algebraic identities, not the
recursive shared-query algorithm or its asymptotic cost bound.
"""
from fractions import Fraction
from itertools import product,combinations
from .fourier_lab import P


def _walsh(x,inverse=False):
    a=list(x);step=1
    while step<8:
        for i in range(0,8,2*step):
            for j in range(i,i+step):
                u,v=a[j],a[j+step];a[j]=(u+v)%P;a[j+step]=(u-v)%P
        step*=2
    return [v*pow(8,P-2,P)%P for v in a] if inverse else a


def _predict(rows):
    # beta row: (-1)^|beta| (2c-3) = -(-1)^|beta| sum_j (-1)^beta_j Q_j.
    return [[(-(-1)**beta.bit_count()*sum((-1)**((beta>>j)&1)*row[i^(1<<j)]
             for j in range(3)))%P for i in range(8)] for beta,row in enumerate(rows)]


def repair_three_queries(rows):
    """Three commuting XOR queries, eight independent length-eight rows.

    Replays the binary m=3 predictor window c in [1,2], with s=2 bad
    rows at every frequency. H has columns (1,beta+1). The two check
    pairs undergo four forward and four inverse Walsh transforms.
    Returns exact product-of-queries rows over F_P.
    """
    if len(rows)!=8 or any(len(row)!=8 for row in rows):raise ValueError('require 8x8 rows')
    if any(type(x) is not int or not 0<=x<P for row in rows for x in row):raise ValueError('require field residues')
    px=_predict(rows)
    def checks(x):return [[sum(row[i]*(beta+1 if h else 1) for beta,row in enumerate(x))%P for i in range(8)] for h in range(2)]
    hp=[_walsh(v) for v in checks(px)];hx=[_walsh(v) for v in checks(rows)]
    a=[[0]*8 for _ in range(2)];za=[[0]*8 for _ in range(2)]
    inv2=pow(2,P-2,P)
    for k in range(8):
        z=(-1)**k.bit_count()
        j0,j1=sorted((k,k^7));u,v=j0+1,j1+1;inv=pow(v-u,P-2,P)
        h0=(hp[0][k]-z*hx[0][k])%P;h1=(hp[1][k]-z*hx[1][k])%P
        e1=(h1-u*h0)*inv%P;e0=(h0-e1)%P
        # g(y)=(3y-y^3)/2, D_z(y)=-(y+2z)/2.
        targets=[]
        for beta,e in ((j0,e0),(j1,e1)):
            pred=(-1)**beta.bit_count()*(2*(beta^k).bit_count()-3)
            targets.append(-(pred+2*z)*inv2*e%P)
        a[1][k]=(targets[1]-targets[0])*inv%P
        a[0][k]=(targets[0]-u*a[1][k])%P
        za[0][k]=z*a[0][k]%P;za[1][k]=z*a[1][k]%P
    aa=[_walsh(v,True) for v in a];zz=[_walsh(v,True) for v in za]
    lift=lambda pair:[[(pair[0][i]+(beta+1)*pair[1][i])%P for i in range(8)] for beta in range(8)]
    Z,FZ=lift(aa),lift(zz);pz=_predict(Z);p3x=_predict(_predict(px))
    return [[((3*px[b][i]-p3x[b][i])*inv2-pz[b][i]+FZ[b][i])%P for i in range(8)] for b in range(8)]


def binary_rectangles(length=3):
    """Finite q=ell=2 rectangle decomposition of the label identity.

    Charged weights expand p(distance) in match-subset indicators.
    Free rectangles cancel nonzero p at odd distance, where Gamma=0.
    Bound length to 5; return (labels, charged, free) with exact weights.
    """
    if type(length) is not int or not 2<=length<=5:raise ValueError('length 2..5')
    labels=list(product(range(2),repeat=length));t=length//2
    def p(k):
        x=Fraction(1)
        for h in range(1,t+1):x*=1-Fraction(k,2*h)
        return x
    from math import comb
    coeff=[]
    for j in range(t+1):coeff.append(p(length-j)-sum(coeff[i]*comb(j,i) for i in range(j)))
    charged=[];free=[]
    for j,weight in enumerate(coeff):
        if not weight:continue
        for chosen in combinations(range(length),j):
            for values in product(range(2),repeat=j):
                side=tuple(i for i,v in enumerate(labels) if all(v[k]==a for k,a in zip(chosen,values)))
                charged.append((side,side,weight))
    # At q=2 each unequal-position rectangle fixes both opposing letters.
    # Thus every off-diagonal pair at odd distance is a singleton rectangle.
    for i,v in enumerate(labels):
        for j,w in enumerate(labels):
            d=sum(a!=b for a,b in zip(v,w))
            if d%2 and p(d):free.append(((i,),(j,),-p(d)))
    return labels,charged,free


def verify_rectangles(length=3):
    labels,charged,free=binary_rectangles(length);n=len(labels)
    matrix=[[Fraction(0) for _ in labels] for _ in labels]
    for I,J,w in charged+free:
        for i in I:
            for j in J:matrix[j][i]+=w
    for I,J,_ in free:
        for i in I:
            for j in J:
                if sum(a!=b for a,b in zip(labels[i],labels[j]))%2!=1:return False
    return all(matrix[i][j]==int(i==j) for i in range(n) for j in range(n))
