"""Persistent native single-sequence execution for frozen CompressedLM.
Owns a copied FP32 latent model and preallocated latent KV cache. No Python
layer orchestration inside a call. This is not a pretrained Pythia executor.
"""
import ctypes as C
from threading import RLock
import numpy as np
class NativeLatentLM:
    def __init__(self,model,library):
        import torch
        from .compressed_lm import CompressedLM
        if type(model) is not CompressedLM or model.training or any(t.requires_grad or t.device.type!='cpu' or t.dtype!=torch.float32 for t in model.parameters()):raise ValueError('frozen CPU latent model')
        self.v,self.d=model.embedding.weight.shape;self.cap=model.max_tokens;self.depth=len(model.blocks)
        self.r=model.blocks[0].attention.rank;self.m=model.blocks[0].up.down.out_features
        if not 2<=self.d<=512 or not 1<=self.depth<=16:raise ValueError('native latent budget')
        arrays=[model.embedding.weight,model.position.weight]
        for b in model.blocks:
            if b.attention.rank!=self.r or b.up.down.out_features!=self.m or b.down.down.out_features!=self.m or b.norm1.eps!=1e-5 or b.norm2.eps!=1e-5:raise ValueError('native block contract')
            a=b.attention;arrays.extend([b.norm1.weight,b.norm1.bias,a.query.weight,a.key.weight,a.value.weight,a.key_out.weight,a.value_out.weight,a.out.weight,b.norm2.weight,b.norm2.bias,b.up.down.weight,b.up.up.weight,b.up.up.bias,b.down.down.weight,b.down.up.weight,b.down.up.bias])
        if model.norm.eps!=1e-5:raise ValueError('native norm contract')
        arrays.extend([model.norm.weight,model.norm.bias])
        w=np.concatenate([t.detach().contiguous().numpy().reshape(-1) for t in arrays])
        self.weight_bytes=w.nbytes;self.cache_bytes=2*self.depth*self.cap*self.r*4
        self._lib=C.CDLL(str(library));self._lock=RLock();self._handle=None;self.position=0
        self._lib.gtc_latent_create.argtypes=[C.c_void_p]+[C.c_size_t]*7;self._lib.gtc_latent_create.restype=C.c_void_p
        self._lib.gtc_latent_destroy.argtypes=[C.c_void_p];self._lib.gtc_latent_destroy.restype=None
        self._lib.gtc_latent_reset.argtypes=[C.c_void_p];self._lib.gtc_latent_reset.restype=C.c_int
        self._lib.gtc_latent_run.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_int];self._lib.gtc_latent_run.restype=C.c_int
        self._handle=self._lib.gtc_latent_create(w.ctypes.data,w.size,self.v,self.d,self.depth,self.r,self.m,self.cap)
        if not self._handle:raise ValueError('native model rejected')
        self.source_weight_bytes=self.weight_bytes
        if hasattr(self._lib,'gtc_latent_weight_bytes'):
            self._lib.gtc_latent_weight_bytes.argtypes=[C.c_void_p];self._lib.gtc_latent_weight_bytes.restype=C.c_size_t
            self.weight_bytes=int(self._lib.gtc_latent_weight_bytes(self._handle))
    def reset(self):
        with self._lock:
            if not self._handle:raise ValueError('closed native model')
            self._lib.gtc_latent_reset(self._handle);self.position=0
    def run(self,ids,*,last_only=False,out=None):
        if type(ids) is not np.ndarray or ids.dtype!=np.int64 or ids.ndim!=1 or not len(ids) or type(last_only) is not bool:raise ValueError('native token contract')
        with self._lock:
            if not self._handle or len(ids)>self.cap-self.position or (1 if last_only else len(ids))*self.v>20000000:raise ValueError('native capacity')
            a=np.ascontiguousarray(ids)
            shape=(1 if last_only else len(a),self.v)
            y=np.empty(shape,np.float32) if out is None else out
            if type(y) is not np.ndarray or y.dtype!=np.float32 or y.shape!=shape or not y.flags.c_contiguous or not y.flags.aligned or not y.flags.writeable or np.shares_memory(a,y):raise ValueError('native output buffer')
            if not a.flags.aligned:raise ValueError('unaligned input')
            rc=self._lib.gtc_latent_run(self._handle,a.ctypes.data,len(a),y.ctypes.data,y.size,int(last_only))
            if rc:raise ValueError('native execution rejected')
            self.position+=len(a);return y
    def close(self):
        with self._lock:
            if self._handle:self._lib.gtc_latent_destroy(self._handle);self._handle=None
    def __del__(self):
        if getattr(self,'_handle',None):self.close()
