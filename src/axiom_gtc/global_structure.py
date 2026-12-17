"""Cross-tile exact rational matrix discovery using modular pivot selection.

Modular rank provides only a lower bound. Admission requires independent
integer coefficient equality over the *whole* original matrix, plus
int64 intermediate bounds. No reconstruction in the execution path.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd,lcm
import numpy as np
from .tiled_structure import discover_tiled

def _domain(w):
    return type(w) is np.ndarray and w.dtype==np.int8 and w.ndim==2 and 1<=w.size<=1048576 and max(w.shape)<=4096

def _pivots(w,limit):
    p=65521;a=w.astype(np.int64)%p
    order=np.arange(len(a));rows=[];cols=[]
    for j in range(a.shape[1]):
        k=len(rows);nz=np.flatnonzero(a[k:,j])
        if not len(nz):continue
        i=k+int(nz[0]);a[[k,i]]=a[[i,k]];order[[k,i]]=order[[i,k]]
        rows.append(int(order[k]));cols.append(j)
        if len(rows)>limit:return None
        a[k]=(a[k]*pow(int(a[k,j]),-1,p))%p
        if k+1<len(a):a[k+1:]=(a[k+1:]-a[k+1:,j:j+1]*a[k:k+1])%p
        if len(rows)==len(a):break
    return rows,cols

def _inverse(m):
    n=len(m);a=[[F(int(v)) for v in row]+[F(i==j) for j in range(n)] for i,row in enumerate(m)]
    for j in range(n):
        k=next((k for k in range(j,n) if a[k][j]),None)
        if k is None:return None
        a[j],a[k]=a[k],a[j];q=a[j][j];a[j]=[v/q for v in a[j]]
        for k in range(n):
            if k!=j:
                q=a[k][j];a[k]=[x-q*y for x,y in zip(a[k],a[j])]
    den=1
    for row in a:
        for x in row[n:]:
            den=lcm(den,x.denominator)
            if den>2**31:return None
    z=[[int(x*den) for x in row[n:]] for row in a]
    if max(abs(x) for row in z for x in row)>2**31-1:return None
    return np.array(z,np.int64),den

def _immutable(a):
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

@dataclass(frozen=True)
class GlobalRank:
    shape:tuple
    left:np.ndarray
    right:np.ndarray
    denominator:int
    @property
    def bytes(self):return 32+self.left.nbytes+self.right.nbytes
    @property
    def operation_estimate(self):
        o,n=self.shape;return 2*self.left.shape[1]*(o+n)+o
    def apply(self,x):
        if not _safe(self) or type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.shape[1] or not 1<=len(x)<=256:raise ValueError('global rank input')
        z=(x.astype(np.int64)@self.right.astype(np.int64).T)@self.left.astype(np.int64).T
        if np.any(z%self.denominator):raise ArithmeticError('nonintegral output')
        return z//self.denominator

def _safe(p):
    if type(p) is not GlobalRank or type(p.shape) is not tuple or len(p.shape)!=2:return False
    o,n=p.shape
    if type(o) is not int or type(n) is not int or not 1<=o<=4096 or not 1<=n<=4096 or o*n>1048576:return False
    a,b=p.left,p.right
    if type(a) is not np.ndarray or type(b) is not np.ndarray or a.dtype not in (np.int8,np.int16,np.int32) or b.dtype!=np.int8 or a.ndim!=2 or b.ndim!=2 or a.shape[0]!=o or b.shape[1]!=n or not 1<=a.shape[1]==b.shape[0]<=8 or type(p.denominator) is not int or not 1<=p.denominator<=2**31:return False
    bounds=[32768*sum(abs(int(v)) for v in row) for row in b]
    return max(bounds)<2**63 and max(sum(abs(int(v))*s for v,s in zip(row,bounds)) for row in a)<2**63

def verify_global(p,w):
    if not _domain(w) or not _safe(p) or p.shape!=w.shape:return False
    # A and B coefficient products are bounded by 8*2^31*128, so
    # integer matrix multiplication is exact for every verified block.
    b=p.right.astype(np.int64)
    for i in range(0,len(w),128):
        if not np.array_equal(p.left[i:i+128].astype(np.int64)@b,w[i:i+128].astype(np.int64)*p.denominator):return False
    return True

def discover_global_rank(w,*,max_rank=8):
    if not _domain(w) or type(max_rank) is not int or not 1<=max_rank<=8:raise ValueError('global discovery budget')
    piv=_pivots(w,max_rank)
    if piv is None or not piv[0]:return None
    rows,cols=piv
    inv=_inverse(w[np.ix_(rows,cols)])
    if inv is None:return None
    a,d=inv;a=w[:,cols].astype(np.int64)@a
    common=gcd(d,int(np.gcd.reduce(np.abs(a).ravel())))
    a//=common;d//=common
    m=int(np.abs(a).max())
    if m>2**31-1:return None
    a=a.astype(np.int8 if m<=127 else np.int16 if m<=32767 else np.int32)
    p=GlobalRank(w.shape,_immutable(a),_immutable(w[rows]),d)
    if p.bytes>=w.nbytes or not verify_global(p,w):return None
    return p

def discover_global(w,*,tile=64,max_rank=8):
    """Prefer a certified full-matrix factor when it reduces storage.
    Otherwise search heterogeneous local structures. This is a bounded
    heuristic portfolio, not a proof of minimum possible storage."""
    if type(tile) is not int or tile not in (32,64,128):raise ValueError('tile')
    p=discover_global_rank(w,max_rank=max_rank)
    return p if p is not None else discover_tiled(w,tile=tile)
