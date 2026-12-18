"""Bounded exact integer structure portfolio, with independent coefficient verification.

Search is finite and deliberately incomplete. Payload bytes count arrays only;
operation estimates are not timings. All routes have int64 execution bounds
for int16 activations and int8 reference coefficients.
"""
from dataclasses import dataclass
from math import gcd,isqrt,lcm
import numpy as np

@dataclass(frozen=True)
class Structure:
    kind:str
    shape:tuple
    data:tuple
    @property
    def bytes(self):
        return 16+sum(a.nbytes if isinstance(a,np.ndarray) else a.bytes if isinstance(a,Structure) else 8 for a in self.data)
    def apply(self,x,*,convolution='direct'):
        if type(x) is not np.ndarray or x.dtype!=np.int16 or x.ndim!=2 or x.shape[1]!=self.shape[1] or not 1<=len(x)<=256:raise ValueError('input contract')
        return _apply(self,x.astype(np.int64),convolution)

def _apply(p,x,convolution='direct'):
    if convolution not in ('direct','ntt'):raise ValueError('convolution policy')
    o,n=p.shape;kind=p.kind;d=p.data
    if kind=='dense':return x@d[0].astype(np.int64).T
    if kind=='sparse':
        rr,cc,v=d;y=np.zeros((len(x),o),np.int64)
        for i,j,z in zip(rr,cc,v):y[:,i]+=x[:,j]*int(z)
        return y
    if kind=='toeplitz':
        if convolution=='ntt':
            from .integer_convolution import toeplitz
            return toeplitz(x,d[0].astype(np.int64),o)
        a=d[0];y=np.zeros((len(x),o),np.int64)
        for k in range(1-n,o):
            lo=max(0,-k);hi=min(n,o-k)
            y[:,lo+k:hi+k]+=x[:,lo:hi]*int(a[k+n-1])
        return y
    if kind=='circulant':
        if convolution=='ntt':
            from .integer_convolution import circulant
            return circulant(x,d[0].astype(np.int64))
        y=np.zeros_like(x)
        for k,z in enumerate(d[0]):
            if z:y+=np.roll(x,k,axis=1)*int(z)
        return y
    if kind=='hadamard':
        y=x.copy();s=1
        while s<n:
            z=y.reshape(len(x),-1,2,s);a=z[:,:,0,:].copy();b=z[:,:,1,:].copy()
            z[:,:,0,:]=a+b;z[:,:,1,:]=a-b;s*=2
        return y*int(d[0])
    if kind=='kron':
        a,b=d;z=x.reshape(len(x),a.shape[1],b.shape[1])@b.astype(np.int64).T
        return np.einsum('ij,bjk->bik',a.astype(np.int64),z).reshape(len(x),o)
    if kind=='rational_low_rank':
        a,b,den=d
        z=(x@b.astype(np.int64).T)@a.astype(np.int64).T
        if np.any(z%den):raise ArithmeticError('nonintegral factor result')
        return z//den
    if kind=='rank1_sparse':
        a,b,rr,cc,v=d;y=(x@b.astype(np.int64))[:,None]*a.astype(np.int64)[None,:]
        for i,j,z in zip(rr,cc,v):y[:,i]+=x[:,j]*int(z)
        return y
    if kind=='split_rows':return np.concatenate([_apply(a,x,convolution) for a in d],axis=1)
    if kind=='split_cols':
        a,b=d;k=a.shape[1];return _apply(a,x[:,:k],convolution)+_apply(b,x[:,k:],convolution)
    raise ValueError('unknown route')

def coefficient(p,i,j):
    """Independent coefficient evaluation, not the execution path."""
    o,n=p.shape;d=p.data;k=p.kind
    if k=='dense':return int(d[0][i,j])
    if k=='sparse':
        rr,cc,v=d;return sum(int(z) for r,c,z in zip(rr,cc,v) if r==i and c==j)
    if k=='toeplitz':return int(d[0][i-j+n-1])
    if k=='circulant':return int(d[0][(i-j)%n])
    if k=='hadamard':return int(d[0])*(-1 if (i&j).bit_count()%2 else 1)
    if k=='kron':
        a,b=d;return int(a[i//b.shape[0],j//b.shape[1]])*int(b[i%b.shape[0],j%b.shape[1]])
    if k=='rational_low_rank':
        a,b,den=d;z=sum(int(x)*int(y) for x,y in zip(a[i],b[:,j]))
        if z%den:raise ValueError('nonintegral coefficient')
        return z//den
    if k=='rank1_sparse':
        a,b,rr,cc,v=d;return int(a[i])*int(b[j])+sum(int(z) for r,c,z in zip(rr,cc,v) if r==i and c==j)
    if k=='split_rows':
        a,b=d;return coefficient(a,i,j) if i<a.shape[0] else coefficient(b,i-a.shape[0],j)
    if k=='split_cols':
        a,b=d;return coefficient(a,i,j) if j<a.shape[1] else coefficient(b,i,j-a.shape[1])
    raise ValueError('unknown route')

def verify(p,w):
    if type(p) is not Structure or type(w) is not np.ndarray or w.dtype!=np.int8 or w.shape!=p.shape:return False
    try:return all(coefficient(p,i,j)==int(w[i,j]) for i in range(w.shape[0]) for j in range(w.shape[1]))
    except (ValueError,TypeError,IndexError):return False

def _sparse(w):
    rr,cc=np.nonzero(w);return rr.astype(np.int16),cc.astype(np.int16),w[rr,cc].copy()

def _rank_exceeds_modular(w,limit):
    """A modular nonzero minor proves a rational rank lower bound.
    A low modular rank is not a proof of low rational rank."""
    p=65521
    a=w.astype(np.int64)%p;r=0
    for j in range(a.shape[1]):
        ids=np.flatnonzero(a[r:,j])
        if not len(ids):continue
        k=r+int(ids[0]);a[[r,k]]=a[[k,r]]
        a[r]=(a[r]*pow(int(a[r,j]),-1,p))%p
        if r+1<len(a):a[r+1:]=(a[r+1:]-a[r+1:,j:j+1]*a[r:r+1])%p
        r+=1
        if r>limit:return True
        if r==len(a):break
    return False

def _rational_rank(w,max_rank=8):
    """Row echelon discovery over Q with independently checked coefficients.
    Basis rows are normalized integer vectors with a single common denominator.
    Both intermediate sums are bounded before admitting int64 execution.
    """
    from fractions import Fraction as F
    o,n=w.shape
    if min(o,n)<8 or _rank_exceeds_modular(w,max_rank):return None
    basis=[];pivots=[];coeff=[]
    for row in w:
        z=[F(int(x)) for x in row];c=[]
        for k,b in zip(pivots,basis):
            q=z[k];c.append(q)
            if q:z=[x-q*y for x,y in zip(z,b)]
        k=next((i for i,x in enumerate(z) if x),None)
        if k is not None:
            if len(basis)>=max_rank:return None
            q=z[k];basis.append([x/q for x in z]);pivots.append(k);c.append(q)
        coeff.append(c)
    r=len(basis)
    # Existing rank-one+sparse route is usually cheaper; avoid redundant search.
    if r<2:return None
    den_b=[];bi=[]
    for b in basis:
        d=1
        for v in b:d=lcm(d,v.denominator)
        if d>2**31:return None
        den_b.append(d);bi.append([int(v*d) for v in b])
    ca=[[c[i]/den_b[i] if i<len(c) else F(0) for i in range(r)] for c in coeff]
    d=1
    for row in ca:
        for v in row:
            d=lcm(d,v.denominator)
            if d>2**31:return None
    ai=[[int(v*d) for v in row] for row in ca]
    def compact(z):
        m=max(abs(v) for row in z for v in row)
        if m>2**31-1:return None
        return np.array(z,dtype=np.int8 if m<=127 else np.int16 if m<=32767 else np.int32)
    a,b=compact(ai),compact(bi)
    if a is None or b is None:return None
    bounds=[32768*sum(abs(int(v)) for v in row) for row in b]
    if max(bounds)>=2**63 or max(sum(abs(int(v))*s for v,s in zip(row,bounds)) for row in a)>=2**63:return None
    return Structure('rational_low_rank',w.shape,(a,b,d))

def _local(w):
    o,n=w.shape;shape=w.shape;out=[Structure('dense',shape,(w.copy(),))]
    rr,cc,v=_sparse(w)
    if len(v)*5<w.nbytes:out.append(Structure('sparse',shape,(rr,cc,v)))
    t=np.concatenate((w[0,1:][::-1],w[:,0]))
    if t.nbytes<w.nbytes:out.append(Structure('toeplitz',shape,(t,)))
    if o==n:
        out.append(Structure('circulant',shape,(w[:,0].copy(),)))
        if n&(n-1)==0:out.append(Structure('hadamard',shape,(int(w[0,0]),)))
    # Integer Kronecker factors: normalize one nonzero block by its gcd.
    for bo in range(2,min(o,16)+1):
        if o%bo:continue
        for bn in range(2,min(n,16)+1):
            if n%bn or bo==o and bn==n:continue
            blocks=w.reshape(o//bo,bo,n//bn,bn).transpose(0,2,1,3)
            idx=np.argwhere(blocks!=0)
            if not len(idx):continue
            i,j,_,_=idx[0];b=blocks[i,j].astype(np.int16)
            g=0
            for z in b.flat:g=gcd(g,int(z))
            b=(b//g).astype(np.int16);u,v=np.argwhere(b!=0)[0];pivot=int(b[u,v])
            a=blocks[:,:,u,v].astype(np.int16)
            if np.any(a%pivot):continue
            a=(a//pivot).astype(np.int16)
            if np.array_equal(np.kron(a,b),w):out.append(Structure('kron',shape,(a,b)))
    # Try a few representative integer rows, correct sparse residual exactly.
    for i in np.unique(np.linspace(0,o-1,min(o,4),dtype=int)):
        b=w[i].astype(np.int16);g=0
        for z in b:g=gcd(g,int(z))
        if not g:continue
        b//=g;j=int(np.argmax(np.abs(b)));a=np.rint(w[:,j]/int(b[j])).astype(np.int16)
        residual=w.astype(np.int32)-a[:,None].astype(np.int32)*b[None,:]
        if residual.min()<-128 or residual.max()>127:continue
        rr,cc,v=_sparse(residual.astype(np.int8))
        if a.nbytes+b.nbytes+rr.nbytes+cc.nbytes+v.nbytes<w.nbytes:out.append(Structure('rank1_sparse',shape,(a,b,rr,cc,v)))
    rank=_rational_rank(w)
    if rank is not None and rank.bytes<w.nbytes:out.append(rank)
    return out

def operation_estimate(p):
    """Scalar multiplication/addition proxy, not measured execution cost."""
    o,n=p.shape;k=p.kind
    if k=='sparse':return 2*len(p.data[2])
    if k=='hadamard':return n*(n.bit_length()-1)+n
    if k=='kron':
        a,b=p.data;return 2*(a.shape[1]*b.shape[0]*b.shape[1]+a.shape[0]*a.shape[1]*b.shape[0])
    if k=='rational_low_rank':return 2*p.data[0].shape[1]*(o+n)+o
    if k=='rank1_sparse':return 2*n+o+2*len(p.data[4])
    if k in ('split_rows','split_cols'):return sum(operation_estimate(q) for q in p.data)+(o if k=='split_cols' else 0)
    return 2*o*n

def discover(w,*,depth=2):
    if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not 1<=w.size<=16384 or max(w.shape)>256 or type(depth) is not int or not 0<=depth<=3:raise ValueError('structure search budget')
    def rec(z,level):
        candidates=_local(z)
        if level:
            o,n=z.shape
            if o>=16:
                k=o//2;candidates.append(Structure('split_rows',z.shape,(rec(z[:k],level-1),rec(z[k:],level-1))))
            if n>=16:
                k=n//2;candidates.append(Structure('split_cols',z.shape,(rec(z[:,:k],level-1),rec(z[:,k:],level-1))))
        for p in sorted(candidates,key=lambda p:(p.bytes,p.kind)):
            if verify(p,z):return p
        raise AssertionError('dense oracle rejected')
    return rec(w,depth)

def discover_tensor(source,**kwargs):
    from .tensor_portfolio import discover_portfolio
    return discover_portfolio(source,**kwargs)

def recurrence_apply(coefficients,initial,steps):
    """Exact bounded integer linear recurrence, no fitted extrapolation."""
    if type(coefficients) is not tuple or type(initial) is not tuple or not 1<=len(coefficients)==len(initial)<=16 or type(steps) is not int or not 0<=steps<=4096 or any(type(v) is not int or abs(v)>2**31 for v in coefficients+initial):raise ValueError('recurrence budget')
    a=list(initial)
    for _ in range(steps):
        z=sum(c*v for c,v in zip(coefficients,a[-len(initial):]))
        if z.bit_length()>4096:raise OverflowError('recurrence magnitude budget')
        a.append(z)
    return tuple(a)

def discover_recurrence(sequence,*,max_order=8,holdout=4):
    """Exact rational solve on prefix, integer coefficients, independent suffix."""
    from fractions import Fraction as F
    if type(sequence) is not tuple or not 8<=len(sequence)<=512 or any(type(v) is not int or v.bit_length()>64 for v in sequence) or type(max_order) is not int or not 1<=max_order<=8 or type(holdout) is not int or not 2<=holdout<len(sequence)//2:raise ValueError('recurrence domain')
    train=sequence[:-holdout]
    for k in range(1,min(max_order,len(train)//2)+1):
        rows=[[F(v) for v in train[i-k:i+1]] for i in range(k,len(train))]
        pivot=0
        for j in range(k):
            p=next((i for i in range(pivot,len(rows)) if rows[i][j]),None)
            if p is None:break
            rows[pivot],rows[p]=rows[p],rows[pivot];v=rows[pivot][j];rows[pivot]=[x/v for x in rows[pivot]]
            for i in range(len(rows)):
                if i!=pivot:
                    v=rows[i][j];rows[i]=[x-v*y for x,y in zip(rows[i],rows[pivot])]
            pivot+=1
        if pivot!=k:continue
        c=tuple(r[-1] for r in rows[:k])
        if any(v.denominator!=1 or abs(v)>2**31 for v in c):continue
        c=tuple(int(v) for v in c)
        if all(sum(a*b for a,b in zip(c,sequence[i-k:i]))==sequence[i] for i in range(k,len(sequence))):return c
    return None
