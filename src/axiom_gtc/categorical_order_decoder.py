"""Observed-only finite categorical likelihood for nonzero detector masks.

Exact over all projected physical alternatives at up to three distinct
locations, conditional on that truncated event count. Higher-order
components are not claimed. A separate BP+OSD fallback handles unsupported
or bounded searches. Zero history conservatively predicts no logical flip. Experimental orders
4/5 use bounded irreducible distinct-signature paths, without repeat/cycle
contributions; those orders are not complete likelihoods.
"""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import ctypes as C
import hashlib,subprocess,tempfile
import numpy as np

def build_library(path=None):
    source=Path(__file__).resolve().parents[2]/'native/correlated_detector/order3.cpp'
    target=Path(path) if path is not None else Path(tempfile.gettempdir())/('axiom-order3-'+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+'.so')
    if not target.is_file():
        # Atomic publication avoids half-built artifacts in parallel workers.
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            out=Path(tmp)/'lib.so'
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(out)],check=True)
            out.replace(target)
    return target

@lru_cache(maxsize=1)
def _load():
    lib=C.CDLL(str(build_library()));vp=C.c_void_p
    lib.r18_create.argtypes=[C.c_uint,C.c_uint,C.c_uint,vp,vp,vp,vp,vp];lib.r18_create.restype=vp
    lib.r18_free.argtypes=[vp];lib.r18_free.restype=None
    lib.r18_decode.argtypes=[vp,vp,C.c_uint,C.c_uint64,vp,vp,vp,vp];lib.r18_decode.restype=C.c_int
    return lib

def _words(v):
    return np.array([(v>>(64*q))&((1<<64)-1) for q in range(8)],dtype=np.uint64)

class CategoricalOrderDecoder:
    def __init__(self,width,k,locations,*,order=3,cap=4_000_000):
        if not 1<=width<=512 or not 1<=k<=16 or order not in (1,2,3,4,5) or cap<1:raise ValueError("decoder domain")
        self.width=width;self.k=k;self.order=order;self.cap=cap;self._last=None
        groups=defaultdict(list)
        for i,alts in enumerate(locations):
            total=sum(alts.values())
            if not 0<=total<1:raise ValueError("categorical probability")
            for (d,v),p in alts.items():
                if not 0<=d<1<<width or not 0<=v<1<<k or not 0<=p<=1:raise ValueError("signature")
                if p and (d or v):groups[d,v].append((i,p/(1-total)))
        keys=sorted(groups);self.group_count=len(keys)
        if not keys:raise ValueError("empty fault catalog")
        masks=np.stack([_words(d) for d,_ in keys]);logical=np.array([v for _,v in keys],np.uint16)
        loc=[];w=[];ptr=[0]
        for key in keys:
            for i,p in groups[key]:loc.append(i);w.append(p)
            ptr.append(len(loc))
        arrays=[masks,logical,np.array(ptr,np.uint32),np.array(loc,np.uint32),np.array(w,np.float64)]
        self._lib=_load();self._handle=self._lib.r18_create(width,k,len(keys),*(x.ctypes.data for x in arrays))
        if not self._handle:raise RuntimeError("native setup failed")
    def close(self):
        if self._handle:self._lib.r18_free(self._handle);self._handle=None
    def __del__(self):
        if getattr(self,'_handle',None):self.close()
    def decode(self,d):
        if not self._handle or not 0<=d<1<<self.width:raise ValueError("closed or detector range")
        if self._last is not None and self._last[0]==d:return self._last[1]
        if d==0:return 0,1.,0,0,0
        m=_words(d);logical=np.zeros(1,np.uint16);conf=np.zeros(1,np.float64);paths=np.zeros(1,np.uint64);checks=np.zeros(1,np.uint64)
        status=self._lib.r18_decode(self._handle,m.ctypes.data,self.order,self.cap,logical.ctypes.data,conf.ctypes.data,paths.ctypes.data,checks.ctypes.data)
        if status<0:raise RuntimeError("native decode failed")
        result=(int(logical[0]),float(conf[0]),int(paths[0]),int(checks[0]),status)
        self._last=(d,result);return result
