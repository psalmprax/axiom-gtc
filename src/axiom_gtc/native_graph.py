"""One native call for a bounded sequential packed INT4 graph."""
import ctypes as C
from contextlib import ExitStack
from .neural_parity import CompiledInt4Graph
class NativeInt4Graph:
    def __init__(self,layers):
        import numpy as np
        self.graph=CompiledInt4Graph(layers);ls=self.graph.layers;self.plans=tuple(t[0] for t in ls);self._bias=tuple(np.frombuffer(t[1],dtype=np.int32) for t in ls);k=len(ls)
        V=C.c_void_p;S=C.c_size_t;I=C.c_int;U=C.c_uint
        self.fn=self.plans[0].lib.gtc_int4_graph;self.fn.argtypes=[V]*6+[S,V,V,S,S,S];self.fn.restype=I
        if any(p.lib._name!=self.plans[0].lib._name for p in self.plans):raise ValueError('same library required')
        self.widths=(S*(k+1))(self.plans[0].n,*(p.o for p in self.plans));self.zeros=(I*(k+1))(ls[0][3],*(t[4] for t in ls));self.shifts=(U*k)(*(t[2] for t in ls));self.relus=(I*k)(*(int(t[5]) for t in ls));self.bias=(V*k)(*(b.ctypes.data for b in self._bias))
    def apply(self,x):
        import numpy as np
        if type(x) is not np.ndarray or x.dtype!=np.int8 or x.ndim!=2 or not x.shape[0] or x.shape[1]!=self.widths[0] or x.shape[0]*max(self.widths)>10000000:raise ValueError('graph input budget')
        x=np.ascontiguousarray(x);y=np.empty((x.shape[0],self.widths[-1]),np.int8)
        with ExitStack() as locks:
            for p in sorted(set(self.plans),key=id):locks.enter_context(p.lock)
            if any(not p.final.alive for p in self.plans):raise ValueError('closed plan')
            ptr=(C.c_void_p*len(self.plans))(*(p.h.value for p in self.plans))
            if self.fn(ptr,self.bias,self.widths,self.zeros,self.shifts,self.relus,len(self.plans),x.ctypes.data,y.ctypes.data,x.shape[0],x.size,y.size):raise ValueError('native graph rejected')
        return y
