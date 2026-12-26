"""Bounded multi-logical CSS affine simulator, LSB convention.

Represents 2**k logical amplitudes plus exact binary Pauli frame, not arbitrary
physical states or a fault-tolerant logical gate implementation.
"""
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType
import math
import numpy as np
from .css_code_sector import parity, rank, columns, byte_tables, dense_signature, SPARSE_CAP


@dataclass(frozen=True)
class MultiCSSCode:
    n: int
    sx: tuple
    sz: tuple
    lx: tuple
    lz: tuple
    _tabs: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.n) is not int or not 1 <= self.n <= 64:
            raise ValueError("physical width")
        for key in ("sx", "sz", "lx", "lz"):
            vals = tuple(getattr(self, key))
            if any(type(v) is not int or not 0 < v < 1 << self.n for v in vals):
                raise ValueError("mask range")
            object.__setattr__(self, key, vals)
        if not 1 <= self.k <= 16 or len(self.lz) != self.k or len(self.sx)+len(self.sz)+self.k != self.n:
            raise ValueError("logical width")
        if rank(self.sx) != len(self.sx) or rank(self.sz) != len(self.sz):
            raise ValueError("dependent checks")
        if any(parity(x,z) for x in self.sx for z in (*self.sz,*self.lz)) or any(parity(x,z) for x in self.lx for z in self.sz):
            raise ValueError("noncommuting check or witness")
        if any(parity(x,z) != (i == j) for i,x in enumerate(self.lx) for j,z in enumerate(self.lz)):
            raise ValueError("logical witnesses not paired")
        object.__setattr__(self,"_tabs",tuple(byte_tables(columns(rows,self.n)) for rows in (self.sz,self.sx,self.lz,self.lx)))

    @property
    def k(self):
        return len(self.lx)

    @property
    def basis_support(self):
        return 1 << len(self.sx)

    def mask(self,v):
        if type(v) is not int or not 0 <= v < 1 << self.n:
            raise ValueError("physical mask range")

    def syndrome(self,x,z):
        self.mask(x);self.mask(z)
        return dense_signature(x,self._tabs[0]),dense_signature(z,self._tabs[1])

    def logical_masks(self,x,z):
        self.mask(x);self.mask(z)
        return dense_signature(x,self._tabs[2]),dense_signature(z,self._tabs[3])

    def branch(self,word):
        self.mask(word)
        if dense_signature(word,self._tabs[0]):
            return None
        return dense_signature(word,self._tabs[2])

    def support_words(self,branch,*,max_support=SPARSE_CAP):
        if type(branch) is not int or not 0 <= branch < 1 << self.k or type(max_support) is not int or not 1 <= max_support <= SPARSE_CAP or self.basis_support > max_support:
            raise ValueError("support budget or branch")
        offset=0
        for i,v in enumerate(self.lx):
            if branch>>i&1:offset ^= v
        words=[offset]
        for x in self.sx:words += [w^x for w in words]
        return words


@dataclass(frozen=True)
class MultiCSSDecoder:
    code: MultiCSSCode
    radius_x: int = 2
    radius_z: int = 2
    max_patterns: int = 100_000
    _tables: tuple = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if not isinstance(self.code,MultiCSSCode) or type(self.max_patterns) is not int or not 1 <= self.max_patterns <= 100_000:
            raise ValueError("decoder budget")
        tables=[]
        for axis,radius in enumerate((self.radius_x,self.radius_z)):
            if type(radius) is not int or not 0 <= radius <= 3 or sum(math.comb(self.code.n,w) for w in range(radius+1)) > self.max_patterns:
                raise ValueError("decoder radius or pattern budget")
            table={}
            for w in range(radius+1):
                for pos in combinations(range(self.code.n),w):
                    mask=sum(1<<p for p in pos)
                    syn=dense_signature(mask,self.code._tabs[axis])
                    char=dense_signature(mask,self.code._tabs[axis+2])
                    if syn not in table:table[syn]=(mask,char)
                    elif table[syn] is not None and table[syn][1]!=char:table[syn]=None
            tables.append(MappingProxyType(table))
        object.__setattr__(self,"_tables",tuple(tables))

    def representative(self,syn):
        if type(syn) is not tuple or len(syn)!=2 or any(type(v) is not int or not 0 <= v < 1<<len(rows) for v,rows in zip(syn,(self.code.sz,self.code.sx))):
            raise ValueError("syndrome range")
        a,b=(t.get(v) for t,v in zip(self._tables,syn))
        return None if a is None or b is None else (a[0],b[0])


class MultiCSSSector:
    """Numerical logical state with exact signed X^x Z^z Pauli frame."""

    def __init__(self,code,state=None):
        if not isinstance(code,MultiCSSCode):raise ValueError("multi-CSS code")
        if state is None:
            state=np.zeros(1<<code.k,complex);state[0]=1
        a=np.array(state,dtype=np.complex128)
        if a.shape!=(1<<code.k,) or not np.isfinite(a).all() or abs(float(np.vdot(a,a).real)-1)>1e-12:
            raise ValueError("normalized logical state")
        self.code=code;self.state=a;self.x=self.z=0;self.sign=1

    def pauli(self,x=0,z=0):
        self.code.mask(x);self.code.mask(z)
        if parity(z,self.x):self.sign=-self.sign
        self.x ^= x; self.z ^= z
        return self

    def syndrome(self):
        return self.code.syndrome(self.x,self.z)

    def canonicalize(self):
        if self.x==self.z==0 and self.sign==1:return self
        if self.syndrome()!=(0,0):raise ValueError("pending syndrome")
        x,z=self.code.logical_masks(self.x,self.z)
        idx=np.arange(len(self.state),dtype=np.int64)
        signs=np.fromiter(((-1 if parity(i,z) else 1) for i in range(len(idx))),dtype=np.int8,count=len(idx))
        out=np.empty_like(self.state);out[idx^x]=self.sign*signs*self.state
        self.state=out;self.x=self.z=0;self.sign=1
        return self

    def correct(self,decoder):
        if not isinstance(decoder,MultiCSSDecoder) or decoder.code!=self.code:raise ValueError("decoder mismatch")
        syn=self.syndrome();rep=decoder.representative(syn)
        if rep is None:return None
        self.pauli(*rep).canonicalize()
        return syn

    def logical(self,u,sites):
        """Abstract one/two logical-qubit gates, first site is gate-local LSB."""
        sites=tuple(sites)
        if not 1 <= len(sites) <= 2 or len(set(sites))!=len(sites) or any(type(q) is not int or not 0 <= q < self.code.k for q in sites):
            raise ValueError("logical sites")
        u=np.asarray(u,dtype=complex);d=1<<len(sites)
        if u.shape!=(d,d) or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(d),rtol=0,atol=1e-12):
            raise ValueError("logical unitary")
        self.canonicalize()
        indexes=np.arange(len(self.state),dtype=np.int64)
        mask=sum(1<<q for q in sites)
        base=indexes[(indexes&mask)==0]
        offsets=[sum(((j>>b)&1)<<q for b,q in enumerate(sites)) for j in range(d)]
        inds=base[None,:] ^ np.array(offsets)[:,None]
        self.state[inds]=u@self.state[inds]
        return self

    @property
    def support(self):
        return self.code.basis_support*int(np.count_nonzero(self.state))

    def amplitude(self,index):
        self.code.mask(index);word=index^self.x;branch=self.code.branch(word)
        if branch is None:return 0j
        return complex(self.sign*(-1 if parity(word,self.z) else 1)*self.state[branch]*2.**(-len(self.code.sx)/2))

    def materialize(self,*,max_support=SPARSE_CAP):
        if type(max_support) is not int or not 1<=max_support<=SPARSE_CAP or self.support>max_support:
            raise ValueError("physical support budget")
        out={}
        for branch in np.flatnonzero(self.state):
            coeff=self.sign*self.state[branch]*2.**(-len(self.code.sx)/2)
            for word in self.code.support_words(int(branch),max_support=max_support):
                out[word^self.x]=complex(-coeff if parity(word,self.z) else coeff)
        return out
