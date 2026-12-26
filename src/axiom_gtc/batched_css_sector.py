"""Opt-in lockstep simulation of independent affine CSS logical states.

Only computational-basis inactive logical factors are compressed. Gates on
inactive logical sites are refused, not silently truncated; use the scalar
factorized sector for promotion. Recovery acts on measured syndrome vectors.
"""
import numpy as np
from .multi_css_sector import MultiCSSCode
from .multi_css_observables import _xor_lookup
from .packed_z_ml import PackedZML
from .native_bchx import NativeBCHX

MAX_ROWS=1024
_MISSING=np.uint64((1<<64)-1)

def _parity(v):
    x=np.array(v,dtype=np.uint64,copy=True)
    for k in (32,16,8,4,2,1):x^=x>>np.uint64(k)
    return (x&np.uint64(1)).astype(np.int8)

def _unsigned(v,length,width):
    a=np.asarray(v)
    if a.shape!=(length,) or a.dtype!=np.dtype("uint64") or (width<64 and np.any(a>=np.uint64(1<<width))):
        raise ValueError("uint64 batch dimension/range")
    return a


class BatchedCSSSector:
    def __init__(self,code,rows,active=(),state=None,*,fixed=None):
        if not isinstance(code,MultiCSSCode) or type(rows) is not int or not 1<=rows<=MAX_ROWS:
            raise ValueError("code or row budget")
        active=tuple(active)
        if active!=tuple(sorted(set(active))) or any(type(q) is not int or not 0<=q<code.k for q in active):
            raise ValueError("active logical sites")
        self.code=code;self.rows=rows;self.active=active;self.amask=sum(1<<q for q in active)
        self.fixed=np.zeros(rows,np.uint64) if fixed is None else _unsigned(fixed,rows,code.k).copy()
        if np.any(self.fixed&np.uint64(self.amask)):raise ValueError("fixed active factor")
        if state is None:
            state=np.zeros((rows,1<<len(active)),complex);state[:,0]=1
        self.state=np.array(state,dtype=np.complex128)
        if self.state.shape!=(rows,1<<len(active)) or not np.isfinite(self.state).all() or not np.allclose(np.sum(abs(self.state)**2,axis=1),1,rtol=0,atol=1e-12):
            raise ValueError("normalized logical batches")
        self.x=np.zeros(rows,np.uint64);self.z=self.x.copy();self.sign=np.ones(rows,np.int8)
        self._tabs=tuple(tuple(np.asarray(t,np.uint64) for t in group) for group in code._tabs)

    @property
    def logical_state_bytes(self):return self.state.nbytes

    def _pack(self,word):
        out=np.zeros(self.rows,np.uint64)
        for i,q in enumerate(self.active):out|=((word>>np.uint64(q))&np.uint64(1))<<np.uint64(i)
        return out

    def _syndrome(self,x,z):
        return _xor_lookup(x,self._tabs[0]),_xor_lookup(z,self._tabs[1])

    def syndrome(self):return self._syndrome(self.x,self.z)

    def pauli(self,x,z):
        x=_unsigned(x,self.rows,self.code.n);z=_unsigned(z,self.rows,self.code.n)
        self.sign*=1-2*_parity(z&self.x);self.x^=x;self.z^=z
        return self

    def canonicalize(self):
        if not np.any(self.x) and not np.any(self.z) and np.all(self.sign==1):return self
        sx,sz=self.syndrome()
        if np.any(sx) or np.any(sz):raise ValueError("pending syndrome in batch")
        lx=_xor_lookup(self.x,self._tabs[2]);lz=_xor_lookup(self.z,self._tabs[3])
        a,b=self._pack(lx),self._pack(lz)
        sign=self.sign*(1-2*_parity(lz&self.fixed))
        if np.any(a) or np.any(b):
            idx=np.arange(self.state.shape[1],dtype=np.uint64)[None,:]
            phase=1-2*_parity(idx&b[:,None])
            out=np.empty_like(self.state);out[np.arange(self.rows)[:,None],(idx^a[:,None]).astype(np.intp)]=self.state*sign[:,None]*phase
            self.state=out
        elif np.any(sign!=1):self.state*=sign[:,None]
        self.fixed^=lx&np.uint64(((1<<self.code.k)-1)^self.amask)
        self.x.fill(0);self.z.fill(0);self.sign.fill(1)
        return self

    def logical(self,u,sites):
        sites=tuple(sites)
        if not 1<=len(sites)<=2 or len(set(sites))!=len(sites) or any(type(q) is not int or q not in self.active for q in sites):
            raise ValueError("unsupported inactive logical gate")
        d=1<<len(sites);u=np.asarray(u,complex)
        if u.shape not in ((d,d),(self.rows,d,d)) or not np.isfinite(u).all() or not np.allclose(np.swapaxes(u.conj(),-1,-2)@u,np.eye(d),rtol=0,atol=1e-12):
            raise ValueError("unitary batch")
        self.canonicalize()
        n=len(self.active);axes=tuple(n-self.active.index(q) for q in reversed(sites))
        perm=(0,)+axes+tuple(q for q in range(1,n+1) if q not in axes)
        work=self.state.reshape((self.rows,)+(2,)*n).transpose(perm).reshape(self.rows,d,-1)
        self.state=(u@work).reshape((self.rows,)+(2,)*n).transpose(tuple(np.argsort(perm))).reshape(self.rows,-1).copy()
        return self

    def correct(self,decoder):
        if getattr(decoder,"code",None)!=self.code or not callable(getattr(decoder,"representative_batch",None)):
            raise ValueError("batch decoder mismatch")
        syn=self.syndrome();x,z,valid=decoder.representative_batch(*syn)
        x=_unsigned(x,self.rows,self.code.n);z=_unsigned(z,self.rows,self.code.n)
        if not isinstance(valid,np.ndarray) or valid.shape!=(self.rows,) or valid.dtype!=np.dtype(bool):raise ValueError("decoder validity vector")
        if not np.all(valid):return None
        actual=self._syndrome(x,z)
        if not all(np.array_equal(a,b) for a,b in zip(actual,syn)):raise ValueError("decoder returned inconsistent representatives")
        return self.pauli(x,z).canonicalize()

class NativeBatchParityDecoder:
    """Native batched X plus exact Z table lookup; native Z batch optional.

    No full physical errors are supplied to either decoder. An invalid result
    is explicitly marked; callers must preserve abstention rather than use 0.
    """
    def __init__(self,x_decoder,z_decoder):
        if not isinstance(x_decoder,NativeBCHX) or not x_decoder.physical_min_weight or getattr(z_decoder,"code",None)!=x_decoder.code:
            raise ValueError("physical minweight X and matched Z code")
        if not isinstance(z_decoder,PackedZML) and not callable(getattr(z_decoder,"representative_batch",None)):
            raise ValueError("exact Z batch decoder required")
        self.code=x_decoder.code;self.x_decoder=x_decoder;self.z_decoder=z_decoder

    def representative_batch(self,sx,sz):
        if not isinstance(sx,np.ndarray) or sx.ndim!=1 or not 1<=len(sx)<=MAX_ROWS:
            raise ValueError("syndrome rows")
        sx=_unsigned(sx,len(sx),len(self.code.sz));sz=_unsigned(sz,len(sx),len(self.code.sx))
        x,xv=self.x_decoder.decode_x_batch(sx)
        if callable(getattr(self.z_decoder,"representative_batch",None)):
            z,zv=self.z_decoder.representative_batch(sz)
        else:
            z=self.z_decoder._table[sz.astype(np.intp)]
            zv=z!=_MISSING;z=np.where(zv,z,np.uint64(0))
        return x,z,xv&zv
