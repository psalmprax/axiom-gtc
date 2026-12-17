"""Opt-in ahead-of-time compilation of independently certified integer DAGs.

Only fixed templates and verified integer node indices enter generated source.
Compilation uses a local trusted C++ compiler, no shell or downloaded code.
"""
import ctypes as C
import hashlib
import platform
from functools import lru_cache
import shutil
import subprocess
import tempfile
from pathlib import Path
from .linear_circuit import LinearCircuit

def emit_source(w,cert):
    if type(cert) is not LinearCircuit or not cert.verify(w):raise ValueError('invalid certificate')
    n=cert.n;o=len(cert.outputs);bounds=[1]*n+[0]
    for op,a,b in cert.nodes:bounds.append(bounds[a]*abs(b) if op=='scale' else bounds[a]+bounds[b])
    limit=(2**63-1)//max(1,max(bounds))
    if limit<1:raise ValueError('intermediate bound exceeds int64')
    lines=['#include <cstdint>','#include <cstddef>',
      'extern "C" int gtc_aot(const int64_t*x,int64_t*y,size_t rows){',
      f'if(!x||!y||!rows||rows>4096||rows>{20000000//(n+o+len(cert.nodes))})return 1;',
      f'for(size_t i=0;i<rows*{n};++i)if(x[i]>{limit}LL||x[i]<-{limit}LL)return 2;',
      'for(size_t r=0;r<rows;++r){']
    # Unrolled SSA eliminates the interpreter dispatch and node loads.
    lines.extend(f'const int64_t v{i}=x[r*{n}+{i}];' for i in range(n))
    lines.append(f'const int64_t v{n}=0;')
    for j,(op,a,b) in enumerate(cert.nodes,n+1):
        expr=f'v{a}*({b}LL)' if op=='scale' else f'v{a}+v{b}'
        lines.append(f'const int64_t v{j}={expr};')
    lines.extend(f'y[r*{o}+{i}]=v{j};' for i,j in enumerate(cert.outputs))
    lines+=['}return 0;}']
    return '\n'.join(lines)+'\n',limit

@lru_cache(maxsize=32)
def _compile_cached(source,exe,compiler_id,machine,flags):
    # Process-private cache: never load pre-existing user-writable binaries.
    tmp=tempfile.TemporaryDirectory(prefix='gtc-aot-')
    path=Path(tmp.name);src=path/'circuit.cpp';lib=path/'circuit.so';src.write_text(source)
    try:
        subprocess.run([exe,'-std=c++17','-O3','-fPIC','-shared',*flags,str(src),'-o',str(lib)],check=True,timeout=60,capture_output=True)
        return tmp,C.CDLL(str(lib)),lib.stat().st_size
    except BaseException:
        tmp.cleanup();raise

class CompiledLinearCircuit:
    def __init__(self,w,certificate,*,compiler='c++',host_tuned=False):
        self.n=certificate.n;self.o=len(certificate.outputs);self.nodes=len(certificate.nodes)
        source,self.input_limit=emit_source(w,certificate)
        exe=shutil.which(compiler)
        if exe is None:raise RuntimeError('trusted local C++ compiler required')
        if type(host_tuned) is not bool:raise ValueError('host tuning flag')
        compiler_id=subprocess.run([exe,'--version'],capture_output=True,check=True,timeout=10).stdout
        flags=('-march=native',) if host_tuned else ()
        self.cache_key=hashlib.sha256(source.encode()+compiler_id+str((platform.machine(),flags)).encode()).hexdigest()
        self._tmp,self._lib,self.binary_bytes=_compile_cached(source,exe,compiler_id,platform.machine(),flags)
        self._fn=self._lib.gtc_aot;self._fn.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t];self._fn.restype=C.c_int
    def apply(self,x):
        import numpy as np
        if type(x) is not np.ndarray or x.dtype!=np.int64 or x.ndim!=2 or x.shape[1]!=self.n or not 1<=len(x)<=4096 or len(x)*(self.n+self.o+self.nodes)>20000000:raise ValueError('compiled circuit input')
        x=np.ascontiguousarray(x);y=np.empty((len(x),self.o),np.int64)
        if self._fn is None:raise ValueError('closed compiled circuit')
        rc=self._fn(x.ctypes.data,y.ctypes.data,len(x))
        if rc==2:raise OverflowError('input exceeds proved intermediate bound')
        if rc:raise ValueError('compiled circuit rejected')
        return y
    def close(self):
        # Shared compiled objects stay alive until cache eviction or process exit.
        self._tmp=None;self._lib=None;self._fn=None
