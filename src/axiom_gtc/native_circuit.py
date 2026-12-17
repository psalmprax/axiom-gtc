"""Native checked int64 execution of independently verified circuits."""
import ctypes as C
from .linear_circuit import LinearCircuit

class NativeLinearCircuit:
    def __init__(self,w,certificate,library):
        import numpy as np
        if type(certificate) is not LinearCircuit or not certificate.verify(w):raise ValueError('invalid circuit certificate')
        self.n=certificate.n;self.o=len(certificate.outputs)
        self._nodes=np.array([(0 if op=='scale' else 1,a,b) for op,a,b in certificate.nodes],np.int64).reshape(-1,3)
        self._outputs=np.array(certificate.outputs,np.int64);self._nodes.flags.writeable=False;self._outputs.flags.writeable=False
        self._lib=C.CDLL(str(library));self._fn=self._lib.gtc_linear_circuit_i64
        self._fn.argtypes=[C.c_void_p]*4+[C.c_size_t]*8;self._fn.restype=C.c_int
    @property
    def encoded_bytes(self):return self._nodes.nbytes+self._outputs.nbytes
    def apply(self,x):
        import numpy as np
        if type(x) is not np.ndarray or x.dtype!=np.int64 or x.ndim!=2 or x.shape[1]!=self.n or not 1<=x.shape[0]<=4096 or x.shape[0]*(self.n+self.o+len(self._nodes))>20000000:raise ValueError('native circuit input')
        x=np.ascontiguousarray(x);y=np.empty((x.shape[0],self.o),np.int64)
        status=self._fn(x.ctypes.data,self._nodes.ctypes.data,self._outputs.ctypes.data,y.ctypes.data,len(x),self.n,self.o,len(self._nodes),x.size,self._nodes.size,self._outputs.size,y.size)
        if status==2:raise OverflowError('circuit intermediate exceeds signed int64')
        if status:raise ValueError('native circuit rejected')
        return y
