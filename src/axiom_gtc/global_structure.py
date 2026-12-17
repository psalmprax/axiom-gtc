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

@dataclass(frozen=True)
class GlobalConvolution:
    shape:tuple
    kind:str
    kernel:np.ndarray
    @property
    def bytes(self):return 32+self.kernel.nbytes
    @property
    def operation_estimate(self):
        # A proxy for transform work, not a measured runtime ranking.
        o,n=self.shape;t=1<<(n+len(self.kernel)-2).bit_length()
        return 12*t*t.bit_length()+o
    def apply(self,x):
        if not _convolution_safe(self) or type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.shape[1] or not 1<=len(x)<=256:raise ValueError('global convolution input')
        from .integer_convolution import toeplitz,circulant
        z=x.astype(np.int64);k=self.kernel.astype(np.int64)
        return toeplitz(z,k,self.shape[0]) if self.kind=='toeplitz' else circulant(z,k)

def _convolution_safe(p):
    if type(p) is not GlobalConvolution or type(p.shape) is not tuple or len(p.shape)!=2:return False
    o,n=p.shape
    if type(o) is not int or type(n) is not int or not 1<=o<=4096 or not 1<=n<=4096 or o*n>1048576:return False
    k=p.kernel
    if type(k) is not np.ndarray or k.dtype!=np.int8 or k.ndim!=1:return False
    return (p.kind=='toeplitz' and len(k)==o+n-1) or (p.kind=='circulant' and o==n==len(k))

def verify_convolution(p,w):
    if not _domain(w) or not _convolution_safe(p) or p.shape!=w.shape:return False
    o,n=p.shape;j=np.arange(n)
    for i in range(0,o,128):
        offsets=np.arange(i,min(i+128,o))[:,None]-j
        z=p.kernel[offsets+n-1] if p.kind=='toeplitz' else p.kernel[offsets%n]
        if not np.array_equal(w[i:i+len(z)],z):return False
    return True

def discover_global_convolution(w):
    if not _domain(w):raise ValueError('global discovery budget')
    o,n=w.shape
    routes=[]
    if o==n:
        routes.append(GlobalConvolution(w.shape,'circulant',_immutable(w[:,0])))
    k=np.concatenate((w[0,1:][::-1],w[:,0]))
    routes.append(GlobalConvolution(w.shape,'toeplitz',_immutable(k)))
    for p in sorted(routes,key=lambda q:q.bytes):
        if p.bytes<w.nbytes and verify_convolution(p,w):return p
    return None

@dataclass(frozen=True)
class GlobalKronecker:
    shape:tuple
    left:np.ndarray
    right:np.ndarray
    @property
    def bytes(self):return 32+self.left.nbytes+self.right.nbytes
    @property
    def operation_estimate(self):
        a,b=self.left,self.right
        return 2*(a.shape[1]*b.shape[0]*b.shape[1]+a.shape[0]*a.shape[1]*b.shape[0])
    def apply(self,x):
        if not _kron_safe(self) or type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.shape[1] or not 1<=len(x)<=256:raise ValueError('global Kronecker input')
        a,b=self.left,self.right
        z=x.astype(np.int64).reshape(len(x),a.shape[1],b.shape[1])@b.astype(np.int64).T
        return np.einsum('ij,bjk->bik',a.astype(np.int64),z).reshape(len(x),self.shape[0])

def _kron_safe(p):
    if type(p) is not GlobalKronecker or type(p.shape) is not tuple or len(p.shape)!=2:return False
    o,n=p.shape
    if type(o) is not int or type(n) is not int or not 1<=o<=4096 or not 1<=n<=4096 or o*n>1048576:return False
    a,b=p.left,p.right
    if any(type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or not x.size or np.any(x<-128) or np.any(x>128) for x in (a,b)):return False
    return (a.shape[0]*b.shape[0],a.shape[1]*b.shape[1])==(o,n)

def verify_kronecker(p,w):
    if not _domain(w) or not _kron_safe(p) or p.shape!=w.shape:return False
    a,b=p.left,p.right;bo,bn=b.shape
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if not np.array_equal(w[i*bo:(i+1)*bo,j*bn:(j+1)*bn],int(a[i,j])*b.astype(np.int32)):return False
    return True

def discover_global_kronecker(w):
    if not _domain(w):raise ValueError('global discovery budget')
    o,n=w.shape;best=None
    for bo in range(2,min(o,64)+1):
        if o%bo:continue
        for bn in range(2,min(n,64)+1):
            if n%bn or bo==o and bn==n:continue
            if 32+2*((o//bo)*(n//bn)+bo*bn)>=min(w.nbytes,best.bytes if best is not None else w.nbytes):continue
            blocks=w.reshape(o//bo,bo,n//bn,bn).transpose(0,2,1,3)
            nonzero=np.flatnonzero(w)
            if not len(nonzero):return None
            i,j=divmod(int(nonzero[0]),n)
            b=blocks[i//bo,j//bn].astype(np.int16);g=int(np.gcd.reduce(np.abs(b).ravel()))
            b=b//g
            u,v=np.argwhere(b!=0)[0];pivot=int(b[u,v])
            a=blocks[:,:,u,v].astype(np.int16)
            if np.any(a%pivot):continue
            a=a//pivot
            p=GlobalKronecker(w.shape,_immutable(a),_immutable(b))
            if verify_kronecker(p,w):best=p
    return best

@dataclass(frozen=True)
class GlobalRowDictionary:
    shape:tuple
    rows:np.ndarray
    index:np.ndarray
    @property
    def bytes(self):return 32+self.rows.nbytes+self.index.nbytes
    @property
    def operation_estimate(self):return 2*self.rows.size+self.shape[0]
    def apply(self,x):
        if not _dictionary_safe(self) or type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.shape[1] or not 1<=len(x)<=256:raise ValueError('dictionary input')
        z=x.astype(np.int64)@self.rows.astype(np.int64).T
        return z[:,self.index]

def _dictionary_safe(p):
    if type(p) is not GlobalRowDictionary or type(p.shape) is not tuple or len(p.shape)!=2:return False
    o,n=p.shape
    if type(o) is not int or type(n) is not int or not 1<=o<=4096 or not 1<=n<=4096 or o*n>1048576:return False
    r,i=p.rows,p.index
    return type(r) is np.ndarray and r.dtype==np.int8 and r.ndim==2 and r.shape[1]==n and 1<=len(r)<=o and type(i) is np.ndarray and i.dtype==np.uint16 and i.shape==(o,) and int(i.max())<len(r)

def verify_dictionary(p,w):
    if not _domain(w) or not _dictionary_safe(p) or p.shape!=w.shape:return False
    for i in range(0,len(w),128):
        if not np.array_equal(p.rows[p.index[i:i+128]],w[i:i+128]):return False
    return True

def discover_global_dictionary(w):
    if not _domain(w):raise ValueError('global discovery budget')
    # Byte-exact keys, not probabilistic hashes. Preserve first occurrence.
    mapping={};rows=[];index=[]
    for row in w:
        key=row.tobytes()
        if key not in mapping:
            mapping[key]=len(rows);rows.append(row.copy())
        index.append(mapping[key])
    p=GlobalRowDictionary(w.shape,_immutable(np.stack(rows)),_immutable(np.array(index,dtype=np.uint16)))
    return p if p.bytes<w.nbytes and verify_dictionary(p,w) else None

@dataclass(frozen=True)
class GlobalScaledDictionary:
    shape:tuple
    rows:np.ndarray
    index:np.ndarray
    scale:np.ndarray
    @property
    def bytes(self):return 32+self.rows.nbytes+self.index.nbytes+self.scale.nbytes
    @property
    def operation_estimate(self):return 2*self.rows.size+2*self.shape[0]
    def apply(self,x):
        if not _scaled_dictionary_safe(self) or type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.shape[1] or not 1<=len(x)<=256:raise ValueError('scaled dictionary input')
        z=x.astype(np.int64)@self.rows.astype(np.int64).T
        return z[:,self.index]*self.scale.astype(np.int64)

def _scaled_dictionary_safe(p):
    if type(p) is not GlobalScaledDictionary or type(p.shape) is not tuple or len(p.shape)!=2:return False
    o,n=p.shape
    if type(o) is not int or type(n) is not int or not 1<=o<=4096 or not 1<=n<=4096 or o*n>1048576:return False
    r,i,s=p.rows,p.index,p.scale
    return (type(r) is np.ndarray and r.dtype in (np.int8,np.int16) and r.ndim==2 and r.shape[1]==n and 1<=len(r)<=o
            and np.all(r>=-128) and np.all(r<=128)
            and type(i) is np.ndarray and i.dtype==np.uint16 and i.shape==(o,) and int(i.max())<len(r)
            and type(s) is np.ndarray and s.dtype==np.int16 and s.shape==(o,) and np.all(s>=-128) and np.all(s<=128))

def verify_scaled_dictionary(p,w):
    if not _domain(w) or not _scaled_dictionary_safe(p) or p.shape!=w.shape:return False
    for i in range(0,len(w),128):
        r=p.rows[p.index[i:i+128]].astype(np.int32)*p.scale[i:i+128,None].astype(np.int32)
        if not np.array_equal(r,w[i:i+128]):return False
    return True

def discover_scaled_dictionary(w):
    """Canonical primitive rows, including sign, integer multiples and zeros.
    INT16 temporaries avoid overflow at the signed INT8 minimum (-128).
    """
    if not _domain(w):raise ValueError('global discovery budget')
    # Normalize in bounded vectorized blocks, preserving first-occurrence
    # dictionary order. The zero row has scale zero but divisor one.
    mapping={};rows=[];index=[];scales=[]
    for start in range(0,len(w),128):
        block=w[start:start+128].astype(np.int16)
        d=np.gcd.reduce(np.abs(block),axis=1)
        first=np.argmax(block!=0,axis=1)
        d=np.where(block[np.arange(len(block)),first]<0,-d,d)
        for row,scale in zip(block,d):
            if scale:row=row//scale
            key=row.tobytes()
            if key not in mapping:
                mapping[key]=len(rows);rows.append(row.copy())
            index.append(mapping[key]);scales.append(scale)
    r=np.stack(rows)
    if np.all(r>=-128) and np.all(r<=127):r=r.astype(np.int8)
    p=GlobalScaledDictionary(w.shape,_immutable(r),_immutable(np.array(index,dtype=np.uint16)),_immutable(np.array(scales,dtype=np.int16)))
    return p if p.bytes<w.nbytes and verify_scaled_dictionary(p,w) else None

def discover_global(w,*,tile=64,max_rank=8):
    """Select the smallest verified global candidate; tile fallback otherwise.
    Storage selection is not a measured execution-time decision."""
    if type(tile) is not int or tile not in (32,64,128):raise ValueError('tile')
    p=discover_global_rank(w,max_rank=max_rank);q=discover_global_convolution(w);k=discover_global_kronecker(w)
    r=discover_global_dictionary(w)
    s=discover_scaled_dictionary(w)
    candidates=[z for z in (p,q,k,r,s) if z is not None]
    return min(candidates,key=lambda z:z.bytes) if candidates else discover_tiled(w,tile=tile)
