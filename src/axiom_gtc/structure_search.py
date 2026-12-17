"""Bounded exact separable and block structure search for INT4 matrices."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class KronCertificate:
    shape:tuple
    left:tuple
    right:tuple
    def verify(self,w):
        import numpy as np
        if type(self.shape) is not tuple or len(self.shape)!=4 or any(type(x) is not int for x in self.shape) or type(self.left) is not tuple or type(self.right) is not tuple:return False
        a,b,c,d=self.shape
        if min(a,b,c,d)<1 or max(a,b,c,d)>4096 or a*b*c*d>4000000 or len(self.left)!=a*b or len(self.right)!=c*d or any(type(x) is not int or abs(x)>8 for x in self.left+self.right):return False
        return type(w) is np.ndarray and w.shape==(a*c,b*d) and np.array_equal(np.kron(np.array(self.left,np.int64).reshape(a,b),np.array(self.right,np.int64).reshape(c,d)),w)

def discover_kron(w,*,max_candidates=32):
    import numpy as np
    if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or not w.size or w.size>4000000 or max(w.shape)>4096 or w.min()<-8 or w.max()>7 or type(max_candidates) is not int or not 1<=max_candidates<=64:raise ValueError('structure search budget')
    o,n=w.shape
    choices=sorted(((a,b,o//a,n//b) for a in range(2,o) if o%a==0 for b in range(2,n) if n%b==0),key=lambda s:s[0]*s[1]+s[2]*s[3])
    for a,b,c,d in choices[:max_candidates]:
        if a*b+c*d>=o*n:continue
        r=w.reshape(a,c,b,d).transpose(0,2,1,3).reshape(a*b,c*d).astype(np.int64)
        nz=np.flatnonzero(r.any(axis=1))
        if not len(nz):return None
        row=r[nz[0]];g=int(np.gcd.reduce(np.abs(row)));v=row//g;j=int(np.flatnonzero(v)[0]);pivot=int(v[j]);u=r[:,j]//pivot
        if not np.array_equal(u[:,None]*v[None,:],r):continue
        cert=KronCertificate((a,b,c,d),tuple(map(int,u)),tuple(map(int,v)))
        if cert.verify(w):return cert
    return None

class KronProjection:
    def __init__(self,w,certificate=None):
        import torch,numpy as np
        if not isinstance(w,torch.Tensor) or w.dtype!=torch.int8 or w.ndim!=2 or w.device.type not in ('cpu','cuda') or not w.numel() or w.numel()>4000000 or w.min().item()<-8 or w.max().item()>7:raise ValueError('invalid weights')
        source=w.cpu().numpy();cert=discover_kron(source) if certificate is None else certificate
        if type(cert) is not KronCertificate or not cert.verify(source):raise ValueError('no valid Kronecker certificate')
        self.a,self.b,self.c,self.d=cert.shape;self.device=w.device;self.n=self.b*self.d;self.o=self.a*self.c
        bound=255*self.n*max(map(abs,cert.left))*max(map(abs,cert.right))
        self._dtype=torch.float32 if w.device.type=='cpu' and torch.get_float32_matmul_precision()=='highest' and bound<2**24 else torch.float64
        self._a=torch.tensor(cert.left,dtype=self._dtype,device=w.device).reshape(self.a,self.b)
        self._b=torch.tensor(cert.right,dtype=self._dtype,device=w.device).reshape(self.c,self.d)
        self.storage_bytes=self._a.element_size()*(self._a.numel()+self._b.numel());self.certificate=cert
    def apply(self,x,*,zero_point=0):
        import torch
        if not isinstance(x,torch.Tensor) or x.dtype!=torch.int8 or x.device!=self.device or x.ndim<2 or x.shape[-1]!=self.n or not x.numel() or max(x.numel(),x.numel()//self.n*self.o)>10000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('invalid projection input')
        rows=x.numel()//self.n
        if rows*(self.b*self.d*self.c+self.a*self.b*self.c)>200000000:raise ValueError('factor work budget')
        dtype=self._dtype if torch.get_float32_matmul_precision()=='highest' else torch.float64
        a,b=self._a.to(dtype),self._b.to(dtype)
        with torch.autocast(device_type=x.device.type,enabled=False):
            t=(x.to(dtype).reshape(rows*self.b,self.d)-zero_point)@b.T
            y=t.reshape(rows,self.b,self.c).transpose(1,2).reshape(rows*self.c,self.b)@a.T
        return y.reshape(rows,self.c,self.a).transpose(1,2).reshape(*x.shape[:-1],self.o).long()

class BlockProjection:
    """Independent row blocks, each certified rank factor or dense fallback."""
    def __init__(self,w,*,block_rows=64,max_rank=16):
        import torch
        from .hybrid_factor import FactorProjection
        if not isinstance(w,torch.Tensor) or w.dtype!=torch.int8 or w.ndim!=2 or not w.numel() or w.numel()>4000000 or max(w.shape)>4096 or w.min().item()<-8 or w.max().item()>7 or type(block_rows) is not int or not 16<=block_rows<=512:raise ValueError('block budget')
        self.o,self.n=w.shape;self.device=w.device;self.parts=[];self.storage_bytes=0;self.factored=0
        for block in w.split(block_rows):
            try:p=FactorProjection(block,max_rank=max_rank)
            except ValueError:p=None
            if p is not None and p.storage_bytes<block.numel():self.parts.append((p,None));self.storage_bytes+=p.storage_bytes;self.factored+=1
            else:
                t=block.clone();self.parts.append((None,t));self.storage_bytes+=t.numel()
    def apply(self,x,*,zero_point=0):
        import torch
        if not isinstance(x,torch.Tensor) or x.dtype!=torch.int8 or x.device!=self.device or x.ndim<2 or x.shape[-1]!=self.n or not x.numel() or max(x.numel(),x.numel()//self.n*self.o)>10000000 or x.numel()//self.n*self.n*self.o>200000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('block input budget')
        return torch.cat([p.apply(x,zero_point=zero_point) if p is not None else ((x.double()-zero_point)@w.double().T).long() for p,w in self.parts],dim=-1)

class StructureProjection:
    """Storage-selected bounded portfolio, not a latency oracle."""
    def __init__(self,w,*,block_rows=64,max_rank=16):
        import torch
        from .hybrid_factor import FactorProjection
        if not isinstance(w,torch.Tensor) or w.dtype!=torch.int8 or w.ndim!=2 or w.device.type not in ('cpu','cuda') or not w.numel() or w.numel()>4000000 or max(w.shape)>4096 or w.min().item()<-8 or w.max().item()>7:raise ValueError('structure budget')
        self.o,self.n=w.shape;self.device=w.device;self.route='dense';self.storage_bytes=w.numel();self._plan=None;self._dense=w.clone()
        for name,make in (('kron',lambda:KronProjection(w)),('rank',lambda:FactorProjection(w,max_rank=max_rank)),('blocks',lambda:BlockProjection(w,block_rows=block_rows,max_rank=max_rank))):
            try:p=make()
            except ValueError:continue
            if p.storage_bytes<self.storage_bytes:self._plan=p;self.route=name;self.storage_bytes=p.storage_bytes;self._dense=None
    def apply(self,x,*,zero_point=0):
        import torch
        if self._plan is not None:return self._plan.apply(x,zero_point=zero_point)
        if not isinstance(x,torch.Tensor) or x.dtype!=torch.int8 or x.device!=self.device or x.ndim<2 or x.shape[-1]!=self.n or not x.numel() or max(x.numel(),x.numel()//self.n*self.o)>10000000 or x.numel()//self.n*self.n*self.o>200000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('dense input budget')
        return ((x.double()-zero_point)@self._dense.double().T).long()
