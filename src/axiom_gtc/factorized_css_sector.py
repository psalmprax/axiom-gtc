"""Opt-in exact logical product-factor compression of a multi-CSS sector.

Only known computational-basis logical factors are removed. A gate touching
one promotes that site before applying the gate; no entanglement truncation.
Physical Pauli frame, syndrome, and logical error actions remain exact.
"""
import numpy as np
from .css_code_sector import parity
from .multi_css_sector import MultiCSSCode,MultiCSSSector


class FactorizedCSSSector:
    def __init__(self,code,active=(),state=None,*,fixed_word=0):
        if not isinstance(code,MultiCSSCode):raise ValueError("multi-CSS code")
        active=tuple(active)
        if any(type(q) is not int or not 0<=q<code.k for q in active) or active!=tuple(sorted(set(active))):
            raise ValueError("active logical sites must be sorted and unique")
        self.code=code;self.active=active;self.fixed_word=fixed_word
        if type(fixed_word) is not int or not 0<=fixed_word<1<<code.k or fixed_word&self.active_mask:
            raise ValueError("fixed logical word")
        if state is None:
            state=np.zeros(1<<len(active),complex);state[0]=1
        a=np.array(state,dtype=np.complex128)
        if a.shape!=(1<<len(active),) or not np.isfinite(a).all() or abs(float(np.vdot(a,a).real)-1)>1e-12:
            raise ValueError("normalized factorized logical state")
        self.state=a;self.x=self.z=0;self.sign=1

    @property
    def active_mask(self):
        return sum(1<<q for q in self.active)

    @property
    def logical_state_bytes(self):
        return self.state.nbytes

    @property
    def support(self):
        return self.code.basis_support*int(np.count_nonzero(self.state))

    @staticmethod
    def _pack(word,sites):
        return sum(((word>>q)&1)<<i for i,q in enumerate(sites))

    def pauli(self,x=0,z=0):
        self.code.mask(x);self.code.mask(z)
        if parity(z,self.x):self.sign=-self.sign
        self.x^=x;self.z^=z
        return self

    def syndrome(self):
        return self.code.syndrome(self.x,self.z)

    def canonicalize(self):
        if self.x==self.z==0 and self.sign==1:return self
        if self.syndrome()!=(0,0):raise ValueError("pending syndrome")
        x,z=self.code.logical_masks(self.x,self.z)
        a,b=self._pack(x,self.active),self._pack(z,self.active)
        sign=self.sign*(-1 if parity(z,self.fixed_word) else 1)
        if a or b:
            idx=np.arange(len(self.state),dtype=np.intp)
            signs=np.fromiter(((-1 if parity(i,b) else 1) for i in range(len(idx))),dtype=np.int8,count=len(idx))
            out=np.empty_like(self.state);out[idx^a]=sign*signs*self.state;self.state=out
        elif sign<0:self.state=-self.state
        self.fixed_word^=x&~self.active_mask
        self.x=self.z=0;self.sign=1
        return self

    def correct(self,decoder):
        if getattr(decoder,"code",None)!=self.code or not callable(getattr(decoder,"representative",None)):
            raise ValueError("decoder mismatch")
        syn=self.syndrome();rep=decoder.representative(syn)
        if rep is None:return None
        if type(rep) is not tuple or len(rep)!=2 or self.code.syndrome(*rep)!=syn:
            raise ValueError("decoder returned inconsistent representative")
        self.pauli(*rep).canonicalize()
        return syn

    def _promote(self,sites):
        new=tuple(sorted(set(self.active)|set(sites)))
        if new==self.active:return
        old=self.active;indices=np.arange(len(self.state),dtype=np.intp)
        slots=np.full(len(indices),self._pack(self.fixed_word,new),dtype=np.intp)
        for i,q in enumerate(old):slots|=((indices>>i)&1)<<new.index(q)
        out=np.zeros(1<<len(new),complex);out[slots]=self.state
        self.active=new;self.fixed_word&=~self.active_mask;self.state=out

    def logical(self,u,sites):
        sites=tuple(sites)
        if not 1<=len(sites)<=2 or len(set(sites))!=len(sites) or any(type(q) is not int or not 0<=q<self.code.k for q in sites):
            raise ValueError("logical sites")
        u=np.asarray(u,dtype=complex);d=1<<len(sites)
        if u.shape!=(d,d) or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(d),rtol=0,atol=1e-12):
            raise ValueError("logical unitary")
        self.canonicalize();self._promote(sites)
        n=len(self.active)
        axes=tuple(n-1-self.active.index(q) for q in reversed(sites))
        perm=axes+tuple(q for q in range(n) if q not in axes)
        work=self.state.reshape((2,)*n).transpose(perm).reshape(d,-1)
        self.state=(u@work).reshape((2,)*n).transpose(tuple(np.argsort(perm))).reshape(-1).copy()
        return self

    def amplitude(self,index):
        self.code.mask(index);word=index^self.x;branch=self.code.branch(word)
        if branch is None or branch&~self.active_mask!=self.fixed_word:return 0j
        return complex(self.sign*(-1 if parity(word,self.z) else 1)*self.state[self._pack(branch,self.active)]*2.**(-len(self.code.sx)/2))

    def to_dense_sector(self):
        """Explicit bounded logical expansion; does not allocate physical support."""
        full=np.zeros(1<<self.code.k,complex)
        for i,v in enumerate(self.state):
            word=self.fixed_word|sum(((i>>j)&1)<<q for j,q in enumerate(self.active))
            full[word]=v
        out=MultiCSSSector(self.code,full);out.x=self.x;out.z=self.z;out.sign=self.sign
        return out
