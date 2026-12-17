"""Finite composition of geometry, matrix-root pencil and Hermite repair."""
from .shared_pencil import P,N,D,shared_pencil_optimized
from .fourier_general import _walsh,_solve,INV2
W=16

def _sign(k,j):return -1 if ((k>>j)&(k>>(D+j))&1)^((k>>3)&(k>>(D+3))&1) else 1

def composed_repair(rows):
    if len(rows)!=W or any(len(row)!=N for row in rows) or any(type(x) is not int or not 0<=x<P for row in rows for x in row):raise ValueError('require 16x256 field residues')
    calls=0
    def linear(rows8):
        nonlocal calls
        out=[[0]*N for _ in range(8)]
        for start in (0,4):
            for j in range(3):
                scaled=[]
                for beta in range(start,start+4):
                    c=-(-1)**(beta.bit_count()+((beta>>j)&1))
                    scaled.append([c*x%P for x in rows8[beta]])
                z,counts=shared_pencil_optimized(scaled,tuple(int(i==j) for i in range(3)))
                calls+=counts['routed_pair_calls']
                for b,row in enumerate(z,start):out[b]=[(a+x)%P for a,x in zip(out[b],row)]
        return out
    def predictor(x):
        # L(a,b)=(b,P a). L^2 applies P to both independent rows.
        def stage(z):
            p=linear(z[::2]);return [row for pair in zip(z[1::2],p) for row in pair]
        return stage(stage(x))
    H=[[pow(b+1,h,P) for b in range(W)] for h in range(4)]
    def checks(x):return [[sum(H[h][b]*x[b][i] for b in range(W))%P for i in range(N)] for h in range(4)]
    px=predictor(rows);hp=[_walsh(v) for v in checks(px)];hx=[_walsh(v) for v in checks(rows)]
    aa=[[0]*N for _ in range(4)];zz=[[0]*N for _ in range(4)]
    for k in range(N):
        signs=[_sign(k,j) for j in range(3)];freq=sum((v<0)<<j for j,v in enumerate(signs));z=signs[0]*signs[1]*signs[2]
        J=[b for b in range(W) if (b//2^freq).bit_count() in (0,3)]
        V=[[H[h][b] for b in J] for h in range(4)]
        e=_solve(V,[(hp[h][k]-z*hx[h][k])%P for h in range(4)])
        targets=[]
        for b,error in zip(J,e):
            beta=b//2;p=(-1)**beta.bit_count()*(2*(beta^freq).bit_count()-3)
            targets.append(-(p+2*z)*INV2*error%P)
        a=_solve(list(zip(*V)),targets)
        for h,x in enumerate(a):aa[h][k]=x;zz[h][k]=z*x%P
    aa=[_walsh(row,True) for row in aa];zz=[_walsh(row,True) for row in zz]
    def lift(x):return [[sum(H[h][b]*x[h][i] for h in range(4))%P for i in range(N)] for b in range(W)]
    Z,FZ=lift(aa),lift(zz);pz=predictor(Z);p3x=predictor(predictor(px))
    out=[[((3*px[b][i]-p3x[b][i])*INV2-pz[b][i]+FZ[b][i])%P for i in range(N)] for b in range(W)]
    return out,{'predictor_applications':4,'matrix_root_stages':8,'spectral_row_conversions':16,'geometric_pair_calls':calls}

def reference(rows):
    signs=[_sign(k,0)*_sign(k,1)*_sign(k,2) for k in range(N)]
    return [_walsh([a*b%P for a,b in zip(_walsh(row),signs)],True) for row in rows]
