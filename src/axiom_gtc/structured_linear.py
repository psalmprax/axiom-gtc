"""Exact repeated-row weight plans and optional native tied-parameter training."""
from dataclasses import dataclass
import ctypes as C

@dataclass(frozen=True)
class Int4Projection:
    in_features:int
    out_features:int
    unique_rows:int
    weights:bytes
    row_ids:bytes
    def __post_init__(self):
        n,o,u=self.in_features,self.out_features,self.unique_rows
        if any(type(x) is not int for x in (n,o,u)) or not 1<=n<=1000000 or not 1<=u<=o<=1000000 or type(self.weights) is not bytes or type(self.row_ids) is not bytes or len(self.weights)!=u*((n+1)//2) or len(self.weights)>10000000 or len(self.row_ids)!=(4*o if u<o else 0):raise ValueError('invalid projection representation')
        if self.row_ids:
            import numpy as np
            if np.frombuffer(self.row_ids,dtype='<u4').max()>=u:raise ValueError('invalid row index')
        if n%2 and any(v&240 for v in self.weights[(n+1)//2-1::(n+1)//2]):raise ValueError('invalid nibble padding')
    @classmethod
    def prepare(cls,w):
        import numpy as np
        from .neural_backend import pack_int4
        dense=pack_int4(w);unique,ids=np.unique(w,axis=0,return_inverse=True)
        n,o=w.shape[1],w.shape[0];ids=ids.reshape(-1).astype('<u4')
        packed=pack_int4(unique)
        if packed.nbytes+ids.nbytes<dense.nbytes:return cls(n,o,unique.shape[0],packed.tobytes(),ids.tobytes())
        return cls(n,o,o,dense.tobytes(),b'')
    @property
    def storage_bytes(self):return len(self.weights)+len(self.row_ids)
    def apply(self,backend,x,*,zero_point=0):
        import numpy as np
        if type(x) is not np.ndarray or x.dtype!=np.int8 or x.ndim<2 or x.shape[-1]!=self.in_features or not x.size:raise ValueError('invalid projection activation')
        rows=x.size//self.in_features
        if rows*self.out_features>10000000:raise ValueError('projection output budget')
        p=np.frombuffer(self.weights,dtype=np.uint8).reshape(self.unique_rows,-1)
        z=backend.linear_int4(x.reshape(rows,self.in_features),p,self.in_features,zero_point=zero_point)
        if self.row_ids:z=z[:,np.frombuffer(self.row_ids,dtype='<u4')]
        return z.reshape(*x.shape[:-1],self.out_features)

class TiedCPU:
    def __init__(self,library):
        self.lib=C.CDLL(str(library));V=C.c_void_p;S=C.c_size_t
        self.f=self.lib.gtc_neural_tied_forward_f64;self.f.argtypes=[V]*4+[S]*8;self.f.restype=C.c_int
        self.b=self.lib.gtc_neural_tied_backward_f64;self.b.argtypes=[V]*6+[S]*10;self.b.restype=C.c_int
    @staticmethod
    def _arrays(x,w,ids):
        import numpy as np
        if type(x) is not np.ndarray or type(w) is not np.ndarray or type(ids) is not np.ndarray or x.dtype!=np.float64 or w.dtype!=np.float64 or ids.dtype!=np.uint32 or x.ndim!=2 or w.ndim!=2 or ids.ndim!=1:raise TypeError('require float64 matrices and uint32 row indices')
        rows,n=x.shape;u,nw=w.shape;o=ids.size
        if not rows or not n or not u or not o or n!=nw or u>o or ids.max()>=u or max(x.size,w.size,rows*o)>10000000 or rows*u*n>200000000:raise ValueError('tied linear shape/work budget')
        return tuple(np.ascontiguousarray(v) for v in (x,w,ids)),(rows,n,u,o,x.size,w.size,ids.size,rows*o)
    def forward(self,x,w,ids):
        import numpy as np
        (x,w,ids),shape=self._arrays(x,w,ids);y=np.empty((shape[0],shape[3]),np.float64)
        if self.f(x.ctypes.data,w.ctypes.data,ids.ctypes.data,y.ctypes.data,*shape):raise ValueError('native tied forward rejected')
        return y
    def backward(self,x,w,ids,dy):
        import numpy as np
        (x,w,ids),shape=self._arrays(x,w,ids)
        if type(dy) is not np.ndarray or dy.dtype!=np.float64 or dy.shape!=(shape[0],shape[3]):raise ValueError('invalid tied gradient')
        dy=np.ascontiguousarray(dy);dx=np.empty_like(x);dw=np.empty_like(w)
        if self.b(x.ctypes.data,w.ctypes.data,ids.ctypes.data,dy.ctypes.data,dx.ctypes.data,dw.ctypes.data,*shape,dx.size,dw.size):raise ValueError('native tied backward rejected')
        return dx,dw

def tied_linear_torch(x,weights,row_ids,*,backend=None):
    """Tied parameters only: gradient aggregates all uses of each unique row.

    Without backend use device-native Torch operations (including CUDA if
    installed). Native backend supports CPU float64 and first derivative.
    Not equivalent to training independent dense rows after initialization.
    """
    import torch
    if x.ndim!=2 or weights.ndim!=2 or row_ids.ndim!=1 or x.shape[1]!=weights.shape[1] or row_ids.dtype!=torch.int64 or x.device!=weights.device or x.device!=row_ids.device or not row_ids.numel() or not weights.shape[0] or row_ids.min().item()<0 or row_ids.max().item()>=weights.shape[0]:raise ValueError('invalid tied tensor shape')
    if backend is None:return torch.nn.functional.linear(x,weights).index_select(-1,row_ids)
    if type(backend) is not TiedCPU or x.device.type!='cpu' or x.dtype!=torch.float64 or weights.dtype!=torch.float64:raise ValueError('native tied linear requires CPU float64')
    from torch.autograd.function import once_differentiable
    import numpy as np
    class NativeTied(torch.autograd.Function):
        @staticmethod
        def forward(ctx,a,w,ids):
            ctx.save_for_backward(a,w,ids)
            return torch.from_numpy(backend.forward(a.detach().numpy(),w.detach().numpy(),ids.detach().numpy().astype(np.uint32)))
        @staticmethod
        @once_differentiable
        def backward(ctx,dy):
            a,w,ids=ctx.saved_tensors
            dx,dw=backend.backward(a.detach().numpy(),w.detach().numpy(),ids.detach().numpy().astype(np.uint32),dy.detach().numpy())
            return torch.from_numpy(dx),torch.from_numpy(dw),None
    return NativeTied.apply(x,weights,row_ids)
