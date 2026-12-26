"""Opt-in verified native syndrome-only BCH X decoder (Linux x86_64 ELF).

Builds actual measured check-to-root maps using the existing certified Python
BCHAxis; native setup independently replays the certificates. No new defaults.
"""
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import threading
import weakref
import numpy as np
from .bch_css_decoder import BCHAxis,SPECTATOR,_express,_measurement_basis
from .multi_css_sector import MultiCSSCode

ROOT=Path(__file__).resolve().parents[2]
NATIVE_LIBRARY=ROOT/'native/bchx/bin/linux-x86_64/libbchx.so'
NATIVE_SHA256='232e310365111d258b1df43455ee8f4176d00d96bd2003f4763db0650a7047b7'
MAX_BATCH=1_000_000
U64=C.c_uint64
UP=C.POINTER(U64)


@lru_cache(maxsize=1)
def _load():
    if platform.system()!='Linux' or platform.machine()!='x86_64':raise RuntimeError('native BCH X artifact requires Linux x86_64; use verified Python decoder on other targets')
    if not NATIVE_LIBRARY.is_file():raise RuntimeError('native BCH X artifact missing; build from repository with native/bchx/build.sh')
    if hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest()!=NATIVE_SHA256:raise RuntimeError('native BCH X artifact SHA-256 mismatch')
    lib=C.CDLL(str(NATIVE_LIBRARY));lib.bchx_abi.argtypes=[];lib.bchx_abi.restype=C.c_uint
    if lib.bchx_abi()!=1:raise RuntimeError('native BCH X ABI mismatch')
    lib.bchx_create.argtypes=[UP,C.c_uint,UP,C.c_uint,C.c_uint,C.c_uint,C.c_uint,U64,U64,UP,C.c_uint,C.c_uint];lib.bchx_create.restype=C.c_void_p
    lib.bchx_free.argtypes=[C.c_void_p];lib.bchx_free.restype=None
    for name in ('bchx_context_bytes','bchx_cache_entries'):
        f=getattr(lib,name);f.argtypes=[C.c_void_p];f.restype=C.c_size_t
    lib.bchx_decode.argtypes=[C.c_void_p,U64,UP];lib.bchx_decode.restype=C.c_int
    lib.bchx_decode_many.argtypes=[C.c_void_p,UP,UP,C.POINTER(C.c_ubyte),C.c_size_t];lib.bchx_decode_many.restype=C.c_int
    return lib


def _array(rows):return (U64*len(rows))(*rows)


class NativeBCHX:
    """Native replacement for `BCHMultiCSSDecoder.decode_x`, not Z or state update.

    Pass the actual verified 64-coordinate `MultiCSSCode` and explicit graph
    target (or None for fixed-Z spectator). Root start/radius are certified
    against measured check rows. `physical_min_weight=True` tries both graph
    spectator hypotheses and uses the same deterministic physical-weight/mask
    tie break as the Python decoder. A valid low-weight representative does not
    prove that the *actual* error lies within the recovery radius.
    """
    def __init__(self,code,root_start=1,radius=6,spectator_x_mask=None,hybrid_radius=2,physical_min_weight=False):
        if not isinstance(code,MultiCSSCode) or code.n!=64:raise ValueError('63+1 multi-CSS geometry required')
        if type(physical_min_weight) is not bool or (physical_min_weight and spectator_x_mask is None):raise ValueError('physical graph-X route requires explicit graph mask')
        if type(hybrid_radius) is not int or type(radius) is not int or not 0<=hybrid_radius<=min(2,radius):raise ValueError('hybrid radius domain')
        if spectator_x_mask is None:
            if any(v&SPECTATOR for v in (*code.lx,*code.lz)):raise ValueError('spectator is not fixed')
            mode=0;graph=0;axis=BCHAxis(code.sz,root_start,radius,'detect')
        else:
            graph=spectator_x_mask
            if type(graph) is not int or not 0<=graph<SPECTATOR:raise ValueError('spectator graph mask')
            _express(SPECTATOR|graph,_measurement_basis(code.sx));mode=2 if physical_min_weight else 1
            axis=BCHAxis(code.sz,root_start,radius,'effective_x',graph)
        lib=_load();maps=tuple(m for group in axis.map_masks for m in group)
        handle=lib.bchx_create(_array(code.sz),len(code.sz),_array(maps),len(maps),root_start,radius,mode,graph,axis._spectator_mask,_array(code.sx),len(code.sx),hybrid_radius)
        if not handle:raise ValueError('native BCH X certificate/setup rejected')
        self.code=code;self._lib=lib;self._handle=handle;self._lock=threading.RLock();self._finalizer=weakref.finalize(self,lib.bchx_free,handle)
        self.root_start=root_start;self.radius=radius;self.spectator_x_mask=spectator_x_mask;self.hybrid_radius=hybrid_radius;self.physical_min_weight=physical_min_weight
        self.context_bytes=int(lib.bchx_context_bytes(handle));self.cache_entries=int(lib.bchx_cache_entries(handle))

    def close(self):
        with self._lock:self._finalizer();self._handle=None

    def __enter__(self):return self
    def __exit__(self,*_):self.close()

    def _open(self):
        if self._handle is None:raise RuntimeError('native BCH X decoder already closed')
        return self._handle

    def decode_x(self,syn):
        if type(syn) is not int or not 0<=syn<1<<len(self.code.sz):raise ValueError('measured syndrome range')
        out=U64()
        with self._lock:status=self._lib.bchx_decode(self._open(),syn,C.byref(out))
        if status<0:raise ValueError('native syndrome domain')
        return int(out.value) if status else None

    def decode_x_batch(self,syndromes):
        """Strict uint64 vector -> (uint64 representatives, bool valid mask).

        Invalid syndromes reject the batch before decoding. Absent bounded
        representatives are zero with valid=False; callers must use validity.
        Native shared library loops on all queries without Python per-item calls.
        """
        if not isinstance(syndromes,np.ndarray) or syndromes.dtype!=np.dtype('uint64') or syndromes.ndim!=1 or syndromes.size>MAX_BATCH:
            raise ValueError('uint64 syndrome vector within query budget required')
        src=np.ascontiguousarray(syndromes);out=np.empty(src.shape,np.uint64);valid=np.empty(src.shape,np.uint8)
        with self._lock:status=self._lib.bchx_decode_many(self._open(),src.ctypes.data_as(UP),out.ctypes.data_as(UP),valid.ctypes.data_as(C.POINTER(C.c_ubyte)),src.size)
        if status<0:raise ValueError('native syndrome batch range')
        return out,valid.astype(bool)
