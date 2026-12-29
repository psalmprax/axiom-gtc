"""Checked direct coefficient kernel with a portable scalar fallback.

The kernel stores only output coefficients; initial recipe values are
evaluated from parity masks inside the loop. No temporary union tensor.
"""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import math,platform
import numpy as np
from .r38_pauli_flow import _bits,_midrad
from .continuous_heisenberg import certified_trig

REGISTER_ENTRIES=16
_U=2.**-53
_ETA=math.ldexp(1.,-1074)
_KIND={"ones":1,"iphase":2,"iphase-bit":3,"minus-product":4,"zero":5,"rotation":6}
class Desc(C.Structure):
    _fields_=[("kind",C.c_int),("width",C.c_int),("phase",C.c_int),("classes",C.c_int),
        ("masks",C.c_uint64*3),("coeff",C.c_double*4),("table",C.c_void_p),("proj",C.c_uint8*32)]

@lru_cache(maxsize=1)
def _load():
    if platform.system()!="Linux" or platform.machine() not in ("x86_64","AMD64"):return None
    path=Path(__file__).resolve().parents[2]/"native/r40_stream/bin/linux-x86_64/libr40_stream.so"
    if not path.is_file():return None
    try:
        lib=C.CDLL(str(path));bucket=lib.gtc_r40_bucket;rotate=lib.gtc_r40_rotate;obs=lib.gtc_r40_observable
    except (OSError,AttributeError):return None
    bucket.argtypes=[C.c_size_t,C.c_size_t,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p];bucket.restype=C.c_int
    rotate.argtypes=[C.c_size_t,C.c_void_p,C.c_size_t,C.c_size_t,C.c_int,C.c_double,C.c_double];rotate.restype=C.c_int
    obs.argtypes=[C.c_size_t,C.c_void_p,C.c_size_t,C.c_size_t,C.c_int,C.c_int,C.c_void_p];obs.restype=C.c_int
    return lib
def native_available():return _load() is not None

def _upadd(a,b):return math.nextafter(a+b,math.inf)
def _upmul(a,b):return math.nextafter(a*b,math.inf)
def _norm(a):return _upadd(abs(a[0]),abs(a[1]))
def _mono(a):
    r,i,e=a
    return e==0 and r in (-1.,0.,1.) and i in (-1.,0.,1.) and abs(r)+abs(i)<=1
def mul(a,b):
    ar,ai,ae=a;br,bi,be=b;r=ar*br-ai*bi;i=ar*bi+ai*br
    if _mono(b):return r,i,ae*(abs(br)+abs(bi))
    if _mono(a):return r,i,be*(abs(ar)+abs(ai))
    A,B=_norm(a),_norm(b)
    e=_upadd(_upadd(_upadd(_upmul(A,be),_upmul(B,ae)),_upmul(ae,be)),
        _upadd(_upmul(16*_U,_upmul(A,B)),128*_ETA))
    return r,i,e
def add(a,b):
    return a[0]+b[0],a[1]+b[1],_upadd(_upadd(a[2],b[2]),_upadd(_upmul(4*_U,_upadd(_norm(a),_norm(b))),8*_ETA))
def _phase(x,p,e):
    return ((x,0.,e),(0.,x,e),(-x,0.,e),(0.,-x,e))[p&3]
def _read(d,word,cls,off,table):
    k=d.kind
    if k==0:
        local=0
        for j in range(d.width):local=(local<<1)|((word>>d.proj[j])&1)
        return tuple(float(v) for v in table[cls,local])
    if k==1:return 1.,0.,0.
    if k==2:return _phase(1.,off,0.)
    a=(word&d.masks[0]).bit_count()%2^(off&1)
    if k==3:return _phase(1.,a*d.phase,0.)
    if k==5:return 1.-a,0.,0.
    b=(word&d.masks[1]).bit_count()%2^((off>>1)&1)
    if k==4:return 1.-2*a*b,0.,0.
    if not a:return (d.coeff[0],0.,d.coeff[1]) if b else (1.,0.,0.)
    if not b:return 0.,0.,0.
    sign=(word&d.masks[2]).bit_count()%2^((off>>2)&1)
    return _phase((-1 if sign else 1)*d.coeff[2],d.phase,d.coeff[3])

def bucket(inputs,union,out,pivot,reps,*,use_native=True):
    """inputs: (scope, query map, recipe or None, numeric table or None)."""
    width=len(union);classes=len(reps);N=1<<len(out)
    if not 1<=classes<=16 or width>30 or len(inputs)>20000:raise ValueError("native bucket bound")
    pos={q:width-1-j for j,q in enumerate(union)}
    desc=(Desc*len(inputs))();cls=np.zeros((len(inputs),classes),dtype=np.uint16)
    offs=np.zeros((len(inputs),classes),dtype=np.uint8)
    buffers=[]
    for k,(scope,labels,recipe,table) in enumerate(inputs):
        d=desc[k];d.width=len(scope);d.classes=max(labels)+1
        if table is not None:
            if recipe is not None or not table.flags.c_contiguous or table.dtype!=np.float64 or table.shape!=(d.classes,1<<len(scope),3):
                raise AssertionError("numeric table layout")
            d.kind=0;d.table=table.ctypes.data
            for j,q in enumerate(scope):d.proj[j]=pos[q]
            cls[k]=[labels[j] for j in reps]
        else:
            if recipe is None or recipe.scope!=scope or recipe.labels!=labels:raise AssertionError("symbolic descriptor")
            d.kind=_KIND[recipe.kind]
            if recipe.kind=="iphase":offs[k]=[recipe.param[j] for j in reps]
            else:
                for j,(mask,off) in enumerate(recipe.lits):d.masks[j]=sum(1<<pos[q] for q in _bits(mask))
                offs[k]=[sum(((off>>j)&1)<<i for i,(_,off) in enumerate(recipe.lits)) for j in reps]
                if recipe.kind=="iphase-bit":d.phase=recipe.param
                if recipe.kind=="rotation":
                    angle,phase=recipe.param;co,si=certified_trig(angle);c,ce=_midrad(co);s,se=_midrad(si)
                    d.phase=phase;d.coeff[:]=(c,ce,s,se)
        buffers.append(table)
    result=np.empty((classes,N,3),dtype=np.float64)
    native=_load() if use_native else None
    p=-1 if pivot is None else union.index(pivot)
    if native is not None:
        code=native.gtc_r40_bucket(len(inputs),classes,width,p,C.addressof(desc),cls.ctypes.data,offs.ctypes.data,result.ctypes.data)
        if code:raise ArithmeticError("native bucket rejected "+str(code))
    else:
        shift=0 if p<0 else width-1-p;low=(1<<shift)-1
        for c in range(classes):
            for j in range(N):
                word=0 if p<0 else ((j&~low)<<1)|(j&low);a=b=(1.,0.,0.)
                for k,d in enumerate(desc):
                    a=mul(a,_read(d,word,int(cls[k,c]),int(offs[k,c]),buffers[k]))
                    if p>=0:b=mul(b,_read(d,word|(1<<shift),int(cls[k,c]),int(offs[k,c]),buffers[k]))
                v=a if p<0 else add(a,b)
                if not all(map(math.isfinite,v)) or v[2]<0:raise ArithmeticError("portable bucket rejected")
                result[c,j]=v
    return result

def _rotate_components(r,i,phase,sign):
    x,y=sign*r,sign*i
    return ((x,y),(-y,x),(-x,-y),(y,-x))[phase&3]
def rotate(state,u,v,phase,c,s,*,use_native=True):
    n=len(state)
    if state.shape!=(n,2) or not state.flags.c_contiguous or state.dtype!=np.float64 or not 0<=u<n or not 0<=v<n:raise ValueError("state layout")
    lib=_load() if use_native else None
    if lib is not None:
        if lib.gtc_r40_rotate(n,state.ctypes.data,u,v,phase,c,s):raise ArithmeticError("native affine rotate")
        return
    for j in range(n):
        k=j^u
        if k<j:continue
        jr,ji=map(float,state[j]);kr,ki=map(float,state[k])
        a,b=_rotate_components(kr,ki,phase-1,-1 if (k&v).bit_count()%2 else 1)
        d,e=_rotate_components(jr,ji,phase-1,-1 if (j&v).bit_count()%2 else 1)
        state[j]=(c*jr+s*a,c*ji+s*b)
        if k!=j:state[k]=(c*kr+s*d,c*ki+s*e)
        if not all(map(math.isfinite,(*state[j],*state[k]))):raise ArithmeticError("portable affine rotate")

def observable(state,u,v,phase,sign,*,use_native=True):
    n=len(state);lib=_load() if use_native else None
    if lib is not None:
        result=C.c_double()
        if lib.gtc_r40_observable(n,state.ctypes.data,u,v,phase,sign,C.byref(result)):raise ArithmeticError("native affine readout")
        return result.value
    total=0.
    for j in range(n):
        k=j^u;r,i=map(float,state[j]);a,b=_rotate_components(*map(float,state[k]),phase,-1 if (k&v).bit_count()%2 else 1)
        total+=r*a+i*b
    return sign*total
