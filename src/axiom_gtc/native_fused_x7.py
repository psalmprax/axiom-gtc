"""Opt-in native fused exact physical-radius-seven X fallback."""
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import threading
import weakref
import numpy as np
from .native_bchx import NativeBCHX,MAX_BATCH,U64,UP,_array
from .bch_css_decoder import BCHAxis,SPECTATOR,_express,_measurement_basis
from .multi_css_sector import MultiCSSCode

ROOT=Path(__file__).resolve().parents[2]
NATIVE_LIBRARY=ROOT/'native/bchx7/bin/linux-x86_64/libbchx7.so'
NATIVE_SHA256='9bde5a8298a8dc155f5791e02d7d3d3f5db4197359b7774206878eb780e1d45e'

@lru_cache(maxsize=1)
def _load():
    if platform.system()!='Linux' or platform.machine()!='x86_64':
        raise RuntimeError('fused X7 artifact requires Linux x86_64; use verified reference elsewhere')
    if not NATIVE_LIBRARY.is_file() or hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest()!=NATIVE_SHA256:
        raise RuntimeError('fused X7 artifact missing or SHA-256 mismatch')
    lib=C.CDLL(str(NATIVE_LIBRARY))
    lib.bchx7_abi.argtypes=[];lib.bchx7_abi.restype=C.c_uint
    if lib.bchx7_abi()!=1:raise RuntimeError('native fused X7 ABI mismatch')
    lib.bchx7_create.argtypes=[UP,C.c_uint,UP,C.c_uint,C.c_uint,U64,UP,C.c_uint,C.c_uint];lib.bchx7_create.restype=C.c_void_p
    lib.bchx7_free.argtypes=[C.c_void_p];lib.bchx7_free.restype=None
    for name in ('bchx7_context_bytes','bchx7_cache_entries'):
        f=getattr(lib,name);f.argtypes=[C.c_void_p];f.restype=C.c_size_t
    lib.bchx7_decode.argtypes=[C.c_void_p,U64,UP];lib.bchx7_decode.restype=C.c_int
    lib.bchx7_decode_many.argtypes=[C.c_void_p,UP,UP,C.POINTER(C.c_ubyte),C.c_size_t];lib.bchx7_decode_many.restype=C.c_int
    return lib

class NativeFusedPhysicalX7(NativeBCHX):
    """Same syndrome-only min-weight contract as NativePhysicalX7.

    Immutable native context independently verifies the same measured root
    maps. Radius-six decoder is the unchanged embedded source; only fallback
    projection/verification and search orchestration are fused. No arbitrary
    radius-seven BCH root or universal weight-seven logical-correction claim.
    """
    MAX_PENDING=16384
    def __init__(self,code,spectator_x_mask,hybrid_radius=2):
        if not isinstance(code,MultiCSSCode) or code.n!=64:raise ValueError('63+1 multi-CSS geometry required')
        graph=spectator_x_mask
        if type(graph) is not int or not 0<=graph<SPECTATOR:raise ValueError('spectator graph mask')
        if type(hybrid_radius) is not int or not 0<=hybrid_radius<=2:raise ValueError('hybrid radius domain')
        _express(SPECTATOR|graph,_measurement_basis(code.sx));axis=BCHAxis(code.sz,1,6,'effective_x',graph)
        lib=_load();maps=tuple(m for group in axis.map_masks for m in group)
        handle=lib.bchx7_create(_array(code.sz),len(code.sz),_array(maps),len(maps),1,graph,_array(code.sx),len(code.sx),hybrid_radius)
        if not handle:raise ValueError('native fused X7 certificate/setup rejected')
        self.code=code;self._lib=lib;self._handle=handle;self._lock=threading.RLock();self._finalizer=weakref.finalize(self,lib.bchx7_free,handle)
        self.root_start=1;self.radius=6;self.spectator_x_mask=graph;self.hybrid_radius=hybrid_radius;self.physical_min_weight=True;self.max_physical_weight=7
        self.context_bytes=int(lib.bchx7_context_bytes(handle));self.cache_entries=int(lib.bchx7_cache_entries(handle))
    @staticmethod
    def _status(status):
        if status==-2:raise RuntimeError('radius-six minimum-weight contract mismatch')
        if status==-3:raise ValueError('radius-seven fallback budget exceeded')
        if status<0:raise ValueError('native fused syndrome domain')
    def decode_x(self,syn):
        if type(syn) is not int or not 0<=syn<1<<len(self.code.sz):raise ValueError('measured syndrome range')
        out=U64()
        with self._lock:status=self._lib.bchx7_decode(self._open(),syn,C.byref(out))
        self._status(status)
        return int(out.value) if status else None
    def decode_x_batch(self,syndromes):
        if not isinstance(syndromes,np.ndarray) or syndromes.dtype!=np.dtype('uint64') or syndromes.ndim!=1 or syndromes.size>MAX_BATCH:
            raise ValueError('uint64 syndrome vector within query budget required')
        src=np.ascontiguousarray(syndromes);out=np.empty(src.shape,np.uint64);valid=np.empty(src.shape,np.uint8)
        with self._lock:status=self._lib.bchx7_decode_many(self._open(),src.ctypes.data_as(UP),out.ctypes.data_as(UP),valid.ctypes.data_as(C.POINTER(C.c_ubyte)),src.size)
        self._status(status)
        return out,valid.astype(bool)
