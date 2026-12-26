"""Opt-in native signed CSS batch frame and transactional recovery.

The decoder sees syndrome only; its valid mask is mandatory. Inconsistent
representatives raise before mutating any row. Logical residuals are applied,
not discarded (an admitted representative is not proof of correct recovery).
"""
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import weakref
import numpy as np
from .batched_css_sector import BatchedCSSSector,_unsigned

ROOT=Path(__file__).resolve().parents[2]
NATIVE_LIBRARY=ROOT/'native/cssframe/bin/linux-x86_64/libcssframe.so'
NATIVE_SHA256='85b3ade6a42eec158d3a75948f12debd8748c48375dd8378a10d9d715de74881'
VP=C.c_void_p
U=C.c_uint
U64=C.c_uint64
SIZE=C.c_size_t

@lru_cache(maxsize=1)
def _load():
    if platform.system()!='Linux' or platform.machine()!='x86_64':
        raise RuntimeError('native CSS frame requires Linux x86_64; use BatchedCSSSector elsewhere')
    if not NATIVE_LIBRARY.is_file() or hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest()!=NATIVE_SHA256:
        raise RuntimeError('native CSS frame binary missing or SHA-256 mismatch')
    lib=C.CDLL(str(NATIVE_LIBRARY))
    lib.cssframe_abi.argtypes=[];lib.cssframe_abi.restype=U
    if lib.cssframe_abi()!=2:raise RuntimeError('CSS frame ABI')
    lib.cssframe_create.argtypes=[VP,U,VP,U,VP,VP,U,U,U64];lib.cssframe_create.restype=VP
    lib.cssframe_free.argtypes=[VP];lib.cssframe_free.restype=None
    lib.cssframe_bytes.argtypes=[];lib.cssframe_bytes.restype=SIZE
    for name,args in (
        ('syndrome',[VP]*5+[SIZE]),
        ('pauli',[VP]*6+[SIZE]),
        ('canonical',[VP]*8+[SIZE,SIZE]),
        ('canonical_real',[VP]*8+[SIZE,SIZE]),
    ):
        f=getattr(lib,'cssframe_'+name);f.argtypes=args;f.restype=C.c_int
    return lib

def _ptr(a):return a.ctypes.data

class NativeFrameCSSSector(BatchedCSSSector):
    """Same abstract gate contract, opt-in exact native frame/character engine."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Native combined tables replace per-sector NumPy copies; immutable code
        # tables are retained by MultiCSSCode itself for independent references.
        del self._tabs
        self.state=np.ascontiguousarray(self.state)
        self._lib=_load()
        sx,sz,lx,lz=(np.asarray(getattr(self.code,k),np.uint64) for k in ('sx','sz','lx','lz'))
        handle=self._lib.cssframe_create(_ptr(sx),len(sx),_ptr(sz),len(sz),_ptr(lx),_ptr(lz),self.code.k,self.code.n,self.amask)
        if not handle:raise ValueError('native CSS frame setup rejected')
        self._handle=handle;self._finalizer=weakref.finalize(self,self._lib.cssframe_free,handle)
        self._zero=np.zeros(self.rows,np.uint64)
    @property
    def frame_payload_bytes(self):return int(self._lib.cssframe_bytes())+self._zero.nbytes
    def close(self):self._finalizer();self._handle=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def _open(self):
        if self._handle is None:raise RuntimeError('native CSS frame closed')
        return self._handle
    def _storage(self,canonical=False):
        fields=((self.x,np.uint64,(self.rows,)),(self.z,np.uint64,(self.rows,)),(self.sign,np.int8,(self.rows,)))
        if canonical:
            dtype=np.float64 if isinstance(self.state,np.ndarray) and self.state.dtype==np.dtype(np.float64) else np.complex128
            fields+=((self.fixed,np.uint64,(self.rows,)),(self.state,dtype,(self.rows,1<<len(self.active))))
        for a,dtype,shape in fields:
            if not isinstance(a,np.ndarray) or a.dtype!=np.dtype(dtype) or a.shape!=shape or not a.flags.c_contiguous or not a.flags.writeable:
                raise ValueError('native frame storage domain')
        if any(np.may_share_memory(a,b) for i,(a,_,__) in enumerate(fields) for b,_,__ in fields[:i]):
            raise ValueError('aliased native frame storage')
    def _syndrome(self,x,z):
        x=np.ascontiguousarray(_unsigned(x,self.rows,self.code.n))
        z=np.ascontiguousarray(_unsigned(z,self.rows,self.code.n))
        sx=np.empty(self.rows,np.uint64);sz=np.empty_like(sx)
        if self._lib.cssframe_syndrome(self._open(),_ptr(x),_ptr(z),_ptr(sx),_ptr(sz),self.rows):
            raise ValueError('native syndrome domain')
        return sx,sz
    def pauli(self,x,z):
        self._storage()
        # Copy prevents aliasing with in-place output arrays (e.g. pauli(q.x,q.z)).
        x=np.array(_unsigned(x,self.rows,self.code.n),copy=True,order='C')
        z=np.array(_unsigned(z,self.rows,self.code.n),copy=True,order='C')
        if self._lib.cssframe_pauli(self._open(),_ptr(self.x),_ptr(self.z),_ptr(self.sign),_ptr(x),_ptr(z),self.rows):
            raise ValueError('native Pauli domain')
        return self
    def _canonical(self,cx,cz):
        self._storage(True)
        # All rows verified before any mutation by native C. The correction
        # and residual character transformation use one in-place operation.
        fn=self._lib.cssframe_canonical_real if self.state.dtype==np.dtype(np.float64) else self._lib.cssframe_canonical
        r=fn(self._open(),_ptr(self.x),_ptr(self.z),_ptr(self.sign),_ptr(self.fixed),_ptr(self.state),_ptr(cx),_ptr(cz),self.rows,self.state.shape[1])
        if r==-2:raise ValueError('pending syndrome or inconsistent representatives in batch')
        if r:raise ValueError('native canonicalization domain')
        return self
    def canonicalize(self):return self._canonical(self._zero,self._zero)
    def correct(self,decoder):
        if getattr(decoder,'code',None)!=self.code or not callable(getattr(decoder,'representative_batch',None)):
            raise ValueError('batch decoder mismatch')
        x,z,valid=decoder.representative_batch(*self.syndrome())
        x=np.array(_unsigned(x,self.rows,self.code.n),copy=True,order="C");z=np.array(_unsigned(z,self.rows,self.code.n),copy=True,order="C")
        if not isinstance(valid,np.ndarray) or valid.shape!=(self.rows,) or valid.dtype!=np.dtype(bool):
            raise ValueError('decoder validity vector')
        if not np.all(valid):return None
        return self._canonical(x,z)
