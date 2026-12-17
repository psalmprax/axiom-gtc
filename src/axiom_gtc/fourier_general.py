"""Finite binary generalizations of the source-pinned repair lemmas.

No recursive geometric tape algorithm or asymptotic speed claim.
"""
from math import comb
P=998244353
INV2=pow(2,P-2,P)

def _walsh(x,inverse=False):
    a=list(x);n=len(a);step=1
    while step<n:
        for i in range(0,n,2*step):
            for j in range(i,i+step):
                u,v=a[j],a[j+step];a[j]=(u+v)%P;a[j+step]=(u-v)%P
        step*=2
    return [v*pow(n,P-2,P)%P for v in a] if inverse else a

def _solve(a,b):
    n=len(b);a=[list(row)+[v] for row,v in zip(a,b)]
    for i in range(n):
        pivot=next(j for j in range(i,n) if a[j][i]%P)
        a[i],a[pivot]=a[pivot],a[i]
        v=pow(a[i][i]%P,P-2,P);a[i]=[x*v%P for x in a[i]]
        for j in range(n):
            if j==i:continue
            v=a[j][i]%P
            if v:a[j]=[(x-v*y)%P for x,y in zip(a[j],a[i])]
    return [row[-1] for row in a]

def _predict(rows,m,u,v):
    n=1<<m;out=[]
    for beta,row in enumerate(rows):
        t=list(row);z=list(t)
        for h in range(1,v-u+1):
            inv=pow(h,P-2,P)
            t=[((m*t[i]-sum((-1 if beta>>j&1 else 1)*t[i^(1<<j)] for j in range(m)))*INV2-(u+h-1)*t[i])*inv%P for i in range(n)]
            z=[(a+pow(-2,h,P)*b)%P for a,b in zip(z,t)]
        scale=-1 if (u-beta.bit_count())%2 else 1
        out.append([scale*x%P for x in z])
    return out

def repair_binary_queries(rows,m,u,v):
    """Finite count predictor + general Vandermonde/Hermite repair.

    Binary XOR queries, one row per shift. Window caller-selected;
    at most 16 exceptional rows per frequency. Newton evaluation over
    this field uses inverses of small factorials, not integral ring lift.
    """
    if type(m) is not int or not 2<=m<=7 or type(u) is not int or type(v) is not int or not 0<=u<=v<=m:raise ValueError('invalid finite repair parameters')
    n=1<<m;s=sum(comb(m,c) for c in range(m+1) if not u<=c<=v)
    if s>16:raise ValueError('exception table ceiling')
    if len(rows)!=n or any(len(row)!=n for row in rows) or any(type(x) is not int or not 0<=x<P for row in rows for x in row):raise ValueError('invalid field rows')
    px=_predict(rows,m,u,v)
    if not s:return px,{'checks':0,'conversions':0,'predictor_applications':1}
    H=[[pow(beta+1,h,P) for beta in range(n)] for h in range(s)]
    def checks(x):return [[sum(H[h][beta]*x[beta][i] for beta in range(n))%P for i in range(n)] for h in range(s)]
    hp=[_walsh(r) for r in checks(px)];hx=[_walsh(r) for r in checks(rows)]
    aa=[[0]*n for _ in range(s)];zz=[[0]*n for _ in range(s)]
    for k in range(n):
        z=-1 if k.bit_count()%2 else 1
        J=[b for b in range(n) if not u<=(b^k).bit_count()<=v]
        V=[[H[h][b] for b in J] for h in range(s)]
        e=_solve(V,[(hp[h][k]-z*hx[h][k])%P for h in range(s)])
        targets=[]
        for b,error in zip(J,e):
            c=(b^k).bit_count();p=(-1 if (u-b.bit_count())%2 else 1)*sum((-2)**h*_general_comb(c-u,h) for h in range(v-u+1))%P
            targets.append(-(p+2*z)*INV2*error%P)
        a=_solve(list(zip(*V)),targets)
        for h,x in enumerate(a):aa[h][k]=x;zz[h][k]=z*x%P
    aa=[_walsh(row,True) for row in aa];zz=[_walsh(row,True) for row in zz]
    def lift(x):return [[sum(H[h][b]*x[h][i] for h in range(s))%P for i in range(n)] for b in range(n)]
    Z,FZ=lift(aa),lift(zz);pz=_predict(Z,m,u,v);p3x=_predict(_predict(px,m,u,v),m,u,v)
    return [[((3*px[b][i]-p3x[b][i])*INV2-pz[b][i]+FZ[b][i])%P for i in range(n)] for b in range(n)],{'checks':s,'conversions':4*s,'predictor_applications':4}

def _general_comb(n,k):
    v=1
    for i in range(1,k+1):v=v*(n-i+1)//i
    return v

def matrix_root_pencil(rows,monomials,b,m):
    """Finite L^b=pI with affine XOR query factors (matrix-root lemma).

    Monomials: h<=3 sequences of b affine factors, each m+1 residues
    (constant followed by query coefficients). b=2 or 4, m<=5.
    All b**h rows are independent inputs. No symbolic monomial expansion
    or asymptotic claims for the general polynomial family.
    """
    if type(b) is not int or b not in (2,4) or type(m) is not int or not 1<=m<=5:raise ValueError('invalid pencil parameters')
    h=len(monomials);n=1<<m;W=b**h
    if not 1<=h<=3 or len(rows)!=W or any(len(row)!=n for row in rows):raise ValueError('invalid pencil shape')
    if any(len(mon)!=b or any(len(f)!=m+1 for f in mon) for mon in monomials):raise ValueError('invalid affine factors')
    if any(type(x) is not int or not 0<=x<P for row in rows for x in row) or any(type(x) is not int or not 0<=x<P for mon in monomials for f in mon for x in f):raise ValueError('invalid field residue')
    root=pow(3,(P-1)//b,P)
    def stage(x):
        out=[[0]*n for _ in range(W)]
        for src,row in enumerate(x):
            prefix=0
            for j,mon in enumerate(monomials):
                stride=b**j;digit=src//stride%b;dest=src+stride*((digit+1)%b-digit);scale=pow(root,prefix,P);f=mon[digit]
                for i in range(n):out[dest][i]=(out[dest][i]+scale*(f[0]*row[i]+sum(f[k+1]*row[i^(1<<k)] for k in range(m))))%P
                prefix+=digit
        return out
    x=rows
    for _ in range(b):x=stage(x)
    return x

def matrix_root_reference(rows,monomials,m):
    n=1<<m
    multipliers=[]
    for k in range(n):
        z=0
        for mon in monomials:
            v=1
            for f in mon:v=v*(f[0]+sum(f[j+1]*(-1 if k>>j&1 else 1) for j in range(m)))%P
            z+=v
        multipliers.append(z%P)
    return [_walsh([x*y%P for x,y in zip(_walsh(row),multipliers)],True) for row in rows]
