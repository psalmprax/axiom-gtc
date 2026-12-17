"""Bounded native CPU attention and nibble-packed linear inference."""
import ctypes as C
from threading import RLock
from weakref import finalize
S=C.c_size_t;V=C.c_void_p
class Packed4:
    def __init__(self,library,w,in_features):
        import numpy as np
        if type(w) is not np.ndarray or w.dtype!=np.uint8 or w.ndim!=2 or type(in_features) is not int or not 1<=in_features<=65536 or not w.shape[0] or w.shape[1]!=(in_features+1)//2 or w.size>10000000:raise ValueError('invalid packed weights')
        self.lib=C.CDLL(str(library));self.n=in_features;self.o=w.shape[0];self.lock=RLock();h=V();w=np.ascontiguousarray(w)
        create=self.lib.gtc_packed4_create;create.argtypes=[V,S,S,S,C.POINTER(V)];create.restype=C.c_int
        free=self.lib.gtc_packed4_free;free.argtypes=[V];free.restype=None
        self.run=self.lib.gtc_packed4_run;self.run.argtypes=[V,V,V,S,S,S,C.c_int];self.run.restype=C.c_int
        storage=self.lib.gtc_packed4_storage;storage.argtypes=[V];storage.restype=S
        if create(w.ctypes.data,self.n,self.o,w.size,C.byref(h)):raise ValueError('native packed plan rejected')
        try:self.final=finalize(self,free,h)
        except BaseException:free(h);raise
        self.h=h;self.storage_bytes=storage(h)
    def close(self):
        with self.lock:self.final()
    def __enter__(self):
        with self.lock:
            if not self.final.alive:raise ValueError('closed plan')
        return self
    def __exit__(self,*args):self.close()
    def __reduce_ex__(self,protocol):raise TypeError('native plan cannot be copied')
    def apply(self,x,*,zero_point=0):
        import numpy as np
        if type(x) is not np.ndarray or x.dtype!=np.int8 or x.ndim!=2 or x.shape[1]!=self.n or not x.shape[0] or max(x.size,x.shape[0]*self.o)>10000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('invalid packed input')
        x=np.ascontiguousarray(x);y=np.empty((x.shape[0],self.o),np.int64)
        with self.lock:
            if not self.final.alive:raise ValueError('closed plan')
            if self.run(self.h,x.ctypes.data,y.ctypes.data,x.shape[0],x.size,y.size,zero_point):raise ValueError('native packed execution rejected')
        return y
class AttentionCPU:
    def __init__(self,library):
        self.lib=C.CDLL(str(library));self.f=self.lib.gtc_attention64;self.f.argtypes=[V]*4+[S]*5+[C.c_int];self.f.restype=C.c_int
        self.b=self.lib.gtc_attention64_backward;self.b.argtypes=[V]*7+[S]*5+[C.c_int];self.b.restype=C.c_int
    @staticmethod
    def _check(q,k,v,causal):
        import numpy as np
        if type(causal) is not bool or any(type(x) is not np.ndarray or x.dtype!=np.float64 or x.ndim!=4 or not x.size or x.size>10000000 for x in (q,k,v)):raise ValueError('require bounded FP64 attention tensors')
        b,h,m,d=q.shape;n=k.shape[2];e=v.shape[3]
        if q.shape[:2]!=k.shape[:2] or k.shape[:3]!=v.shape[:3] or k.shape[3]!=d or (causal and m!=n) or b*h*m*e>10000000 or b*h*m*n*max(d,e)>100000000:raise ValueError('attention shape/work budget')
        return tuple(np.ascontiguousarray(x) for x in (q,k,v)),(b*h,m,n,d,e,int(causal))
    def forward(self,q,k,v,*,causal=False):
        import numpy as np
        (q,k,v),shape=self._check(q,k,v,causal);y=np.empty((*q.shape[:3],v.shape[-1]),np.float64)
        if self.f(q.ctypes.data,k.ctypes.data,v.ctypes.data,y.ctypes.data,*shape):raise ValueError('native attention rejected')
        return y
    def backward(self,q,k,v,dy,*,causal=False):
        import numpy as np
        (q,k,v),shape=self._check(q,k,v,causal)
        if type(dy) is not np.ndarray or dy.dtype!=np.float64 or dy.shape!=(*q.shape[:3],v.shape[-1]):raise ValueError('invalid attention gradient')
        dy=np.ascontiguousarray(dy);g=tuple(np.empty_like(x) for x in (q,k,v))
        if self.b(*(x.ctypes.data for x in (q,k,v,dy,*g)),*shape):raise ValueError('native attention backward rejected')
        return g

def requantize(plan,x,bias,*,shift,zero_point=0,output_zero=0,relu=False):
    """Integer bias, ties-to-even power-of-two shift, ReLU, int8 clamp."""
    import numpy as np
    if type(plan) is not Packed4 or type(x) is not np.ndarray or x.dtype!=np.int8 or x.ndim!=2 or x.shape[1]!=plan.n or not x.shape[0] or max(x.size,x.shape[0]*plan.o)>10000000 or type(bias) is not np.ndarray or bias.dtype!=np.int32 or bias.shape!=(plan.o,) or type(shift) is not int or not 0<=shift<=31 or type(relu) is not bool or any(type(z) is not int or not -128<=z<=127 for z in (zero_point,output_zero)):raise ValueError('invalid requantization')
    f=plan.lib.gtc_packed4_requant;f.argtypes=[V]*4+[S]*4+[C.c_int,C.c_int,C.c_uint,C.c_int];f.restype=C.c_int
    x=np.ascontiguousarray(x);bias=np.ascontiguousarray(bias);y=np.empty((x.shape[0],plan.o),np.int8)
    with plan.lock:
        if not plan.final.alive:raise ValueError('closed plan')
        if f(plan.h,x.ctypes.data,bias.ctypes.data,y.ctypes.data,x.shape[0],x.size,y.size,bias.size,zero_point,output_zero,shift,int(relu)):raise ValueError('native requantization rejected')
    return y

class CompiledInt4Graph:
    """Static sequential linear/bias/ReLU/requantize graph; no general tracing."""
    def __init__(self,layers):
        import numpy as np
        from itertools import islice
        layers=tuple(islice(layers,65))
        if not 1<=len(layers)<=64:raise ValueError('graph size budget')
        self.layers=[];last=None
        for plan,bias,shift,zin,zout,relu in layers:
            if type(plan) is not Packed4 or type(bias) is not np.ndarray or bias.dtype!=np.int32 or bias.shape!=(plan.o,) or type(shift) is not int or not 0<=shift<=31 or type(relu) is not bool or any(type(z) is not int or not -128<=z<=127 for z in (zin,zout)) or (last is not None and last!=(plan.n,zin)):raise ValueError('invalid graph edge')
            self.layers.append((plan,bias.tobytes(),shift,zin,zout,relu));last=(plan.o,zout)
        self.layers=tuple(self.layers)
    def apply(self,x):
        import numpy as np
        for p,b,s,zi,zo,r in self.layers:x=requantize(p,x,np.frombuffer(b,dtype=np.int32),shift=s,zero_point=zi,output_zero=zo,relu=r)
        return x
