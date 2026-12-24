"""Fused CPU byte-transformer sessions; supports FP32, FP16, and symmetric INT8."""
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
        raise RuntimeError('requires AVX512F or AVX2 with FMA and F16C')
    ptr=np.ctypeslib.ndpointer(np.float32,1,flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE'))
    module.step_token.argtypes=[c.POINTER(c.c_void_p)]+[c.c_int]*6+[ptr,ptr,ptr]
    module.step_token.restype=c.c_int
    return module


def _pack_int8_blocked(arr):
    """Per-output-row symmetric INT8 packed in 64-output blocks: [64 f32 scales][n*64 i8]."""
    m,n=arr.shape
    blocks=[]
    for r in range(0,m,64):
        sub=arr[r:r+64]
        amax=np.abs(sub).max(axis=1)
        scale=np.where(amax>0,amax/127.0,1.0).astype(np.float32)
        q=np.rint(sub/scale[:,None]).clip(-127,127).astype(np.int8)
        # Transpose to (n, 64) for contiguous 64-output loads per input j.
        blocks.append(scale.tobytes()+np.ascontiguousarray(q.T).tobytes())
    return np.frombuffer(b''.join(blocks),dtype=np.uint8).copy()


class NativeDecoder:
    def __init__(self,w,*,packed,blocked=False,int8=False,keep_head_fp16=False):
        if (type(packed) is not bool or type(blocked) is not bool
                or type(int8) is not bool or type(keep_head_fp16) is not bool):
            raise ValueError('invalid precision')
        self._d,self._context,self._layers=validate(w)
        self._fn=_load().step_token
        if int8:
            if self._d%64:
                raise ValueError('int8 blocked projection requires width divisible by 64')
            fp16_keys=('tokens','positions','head') if keep_head_fp16 else ('tokens','positions')
            if any(np.abs(w[k]).max()>65504 for k in fp16_keys):
                raise ValueError('outside FP16 range')
            self._format=5 if keep_head_fp16 else 4
        else:
            if keep_head_fp16:
                raise ValueError('keep_head_fp16 requires int8=True')
            if blocked and self._d%64:
                raise ValueError('blocked projection requires width divisible by 64')
            self._format=int(packed)+2*int(blocked)
            if packed and any(np.abs(a).max()>65504 for a in w.values()):
                raise ValueError('outside FP16 range')
        dtype=np.float16 if packed else np.float32
        def convert(k):
            a=w[k]
            if int8:
                if k in ('tokens','positions'):
                    return np.array(a,dtype=np.float16,order='C',copy=True)
                if keep_head_fp16 and k=='head':
                    b=a.reshape(-1,64,a.shape[1]).transpose(0,2,1)
                    return np.array(b,dtype=np.float16,order='C',copy=True)
                return _pack_int8_blocked(a)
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
