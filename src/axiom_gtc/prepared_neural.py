"""Prepared CPU integer inference plans. NumPy optional."""
import ctypes as C
from threading import RLock
from weakref import finalize
class PreparedLinear:
    """Immutable native copied weight plan; context-managed lifetime."""
    def __init__(self,backend,w,*,bits=8,in_features=None):
        import numpy as np
        if type(bits) is not int or bits not in (4,8) or type(w) is not np.ndarray or w.ndim!=2 or w.dtype!=(np.int8 if bits==8 else np.uint8):raise TypeError('invalid plan weights')
        if bits==8:
            if in_features is not None:raise ValueError('in_features only needed for INT4')
            in_features=w.shape[1]
        if type(in_features) is not int or not 1<=in_features<=65536 or not w.shape[0] or w.shape[1]!=(in_features if bits==8 else (in_features+1)//2) or w.size>10000000:raise ValueError('plan shape budget')
        V=C.c_void_p;S=C.c_size_t;lib=backend.lib
        create=lib.gtc_neural_plan_create;create.argtypes=[V,S,S,S,C.c_int,C.POINTER(V)];create.restype=C.c_int
        free=lib.gtc_neural_plan_free;free.argtypes=[V];free.restype=None
        execute=lib.gtc_neural_plan_execute;execute.argtypes=[V,V,V,S,S,S,C.c_int];execute.restype=C.c_int
        w=np.ascontiguousarray(w);h=V();self._lock=RLock();self._backend=backend
        try:
            if create(w.ctypes.data,in_features,w.shape[0],w.size,bits,C.byref(h)) or not h.value:raise ValueError('native plan rejected')
            self._finalizer=finalize(self,free,h)
        except BaseException:
            if h.value:free(h)
            raise
        self._h=h;self._execute=execute;self._in=in_features;self._out=w.shape[0]
    def close(self):
        with self._lock:self._finalizer()
    def __enter__(self):
        with self._lock:
            if not self._finalizer.alive:raise ValueError('plan closed')
        return self
    def __exit__(self,*args):self.close()
    def __reduce_ex__(self,protocol):raise TypeError('native plan cannot be copied')
    def apply(self,x,*,zero_point=0):
        import numpy as np
        if type(x) is not np.ndarray or x.dtype!=np.int8 or x.ndim!=2 or x.shape[1]!=self._in or not x.shape[0] or max(x.size,x.shape[0]*self._out)>10000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('invalid plan input')
        x=np.ascontiguousarray(x);y=np.empty((x.shape[0],self._out),np.int64)
        with self._lock:
            if not self._finalizer.alive:raise ValueError('plan closed')
            if self._execute(self._h,x.ctypes.data,y.ctypes.data,x.shape[0],x.size,y.size,zero_point):raise ValueError('native plan execute rejected')
        return y

class PreparedConv:
    """Ungrouped prepared INT8 convolution, bounded patch tiles in native code."""
    def __init__(self,backend,w):
        import numpy as np
        if type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim not in (3,4,5) or not w.size:raise TypeError('require int8 convolution weights')
        self._ci=w.shape[1];self._kernel=w.shape[2:];self._co=w.shape[0]
        V=C.c_void_p;S=C.c_size_t
        self._fn=backend.lib.gtc_neural_plan_conv;self._fn.argtypes=[V]*8+[S]*4+[C.c_int];self._fn.restype=C.c_int
        self._plan=PreparedLinear(backend,w.reshape(w.shape[0],-1))
    def close(self):self._plan.close()
    def __enter__(self):self._plan.__enter__();return self
    def __exit__(self,*args):self.close()
    def apply(self,x,*,stride=1,padding=0,dilation=1,zero_point=0):
        import numpy as np,math
        d=len(self._kernel)
        if type(x) is not np.ndarray or x.dtype!=np.int8 or x.ndim!=d+2 or x.shape[1]!=self._ci or not x.size or x.size>10000000 or type(zero_point) is not int or not -128<=zero_point<=127:raise ValueError('invalid convolution input')
        def axis(v,low):
            v=(v,)*d if type(v) is int else tuple(v)
            if len(v)!=d or any(type(i) is not int or not low<=i<=4096 for i in v):raise ValueError('invalid axis setting')
            return v
        st,pa,di=axis(stride,1),axis(padding,0),axis(dilation,1)
        os=tuple((s+2*p-(k-1)*z-1)//t+1 for s,p,k,z,t in zip(x.shape[2:],pa,self._kernel,di,st))
        if min(os)<=0 or x.shape[0]*self._co*math.prod(os)>10000000:raise ValueError('convolution output budget')
        A=C.c_size_t*3;sh,ke,st,di=[A(*((1,)*(3-d)+tuple(v))) for v in (x.shape[2:],self._kernel,st,di)];pa=A(*((0,)*(3-d)+pa))
        x=np.ascontiguousarray(x);y=np.empty((x.shape[0],self._co,*os),np.int64)
        with self._plan._lock:
            if not self._plan._finalizer.alive:raise ValueError('plan closed')
            if self._fn(self._plan._h,x.ctypes.data,y.ctypes.data,sh,ke,st,pa,di,x.shape[0],self._ci,x.size,y.size,zero_point):raise ValueError('native prepared convolution rejected')
        return y
