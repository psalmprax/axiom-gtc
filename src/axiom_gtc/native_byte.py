"""Fused CPU byte-transformer sessions, both precisions share the same schedule."""
from functools import lru_cache
import ctypes as c
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from .byte_decoder import validate,shapes


@lru_cache(maxsize=1)
def _load():
    with TemporaryDirectory() as work:
        lib=Path(work)/'byte.so'
        src=Path(__file__).with_name('byte_step.c')
        subprocess.run(['cc','-shared','-fPIC','-O3','-std=c11',str(src),'-lm','-o',str(lib)],check=True)
        module=c.CDLL(str(lib))
    if not module.supported():
        raise RuntimeError('requires AVX512F, FMA and F16C')
    ptr=np.ctypeslib.ndpointer(np.float32,1,flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE'))
    module.step_token.argtypes=[c.POINTER(c.c_void_p)]+[c.c_int]*6+[ptr,ptr,ptr]
    module.step_token.restype=c.c_int
    return module


class NativeDecoder:
    def __init__(self,w,*,packed,blocked=False):
        if type(packed) is not bool:
            raise ValueError('invalid precision')
        self._d,self._context,self._layers=validate(w)
        self._fn=_load().step_token
        if type(blocked) is not bool or (blocked and self._d%64):
            raise ValueError('blocked projection requires width divisible by 64')
        self._format=int(packed)+2*int(blocked)
        dtype=np.float16 if packed else np.float32
        if packed and any(np.abs(a).max()>65504 for a in w.values()):
            raise ValueError('outside FP16 range')
        def convert(k):
            a=w[k]
            if blocked and k not in ('tokens','positions'):
                a=a.reshape(-1,64,a.shape[1]).transpose(0,2,1)
            return np.array(a,dtype=dtype,order='C',copy=True)
        self._weights=tuple(convert(k) for k in shapes(self._d,self._context,self._layers))
        self._buffers=(c.c_void_p*len(w))(*(v.ctypes.data for v in self._weights))
        self._kv=np.empty(2*self._layers*self._context*self._d,dtype='f')
        self._work=np.empty(8*self._d+self._context,dtype='f')
        self.reset()

    @property
    def weight_bytes(self):
        return sum(x.nbytes for x in self._weights)

    @property
    def session_bytes(self):
        return self._kv.nbytes+self._work.nbytes

    def reset(self):
        self._pos=0

    def step(self,token):
        if type(token) is not int or not 0<=token<=255 or self._pos>=self._context:
            raise ValueError('invalid token or full context')
        out=np.empty(256,dtype='f')
        if self._fn(self._buffers,self._format,self._d,self._context,self._layers,
                    self._pos,token,self._kv,out,self._work) or not np.isfinite(out).all():
            raise ArithmeticError('native decode failed')
        self._pos+=1
        return out
