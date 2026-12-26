"""Exact bounded direct-sum CSS simulator for >64 physical data coordinates.

Disjoint constituent codes retain native 64-bit syndrome decoders. Python
integers hold global masks; logical factors are merged exactly, never truncated.
The result is a composition, not a newly discovered distance-improved code.
"""
from dataclasses import dataclass
import numpy as np
from .multi_css_sector import MultiCSSCode
from .css_code_sector import parity

MAX_BLOCKS=4
MAX_FACTOR_SITES=16

@dataclass(frozen=True)
class DirectSumCSSCode:
    blocks: tuple

    def __post_init__(self):
        blocks=tuple(self.blocks)
        if not 1<=len(blocks)<=MAX_BLOCKS or any(not isinstance(c,MultiCSSCode) for c in blocks):
            raise ValueError('bounded CSS blocks')
        object.__setattr__(self,'blocks',blocks)

    @property
    def n(self):return sum(c.n for c in self.blocks)
    @property
    def k(self):return sum(c.k for c in self.blocks)
    @property
    def basis_support(self):return 1<<sum(len(c.sx) for c in self.blocks)
    def mask(self,v):
        if type(v) is not int or not 0<=v<1<<self.n:raise ValueError('physical mask domain')
    def split(self,v):
        self.mask(v);out=[]
        for c in self.blocks:out.append(v&((1<<c.n)-1));v>>=c.n
        return tuple(out)
    def join(self,words):
        if len(words)!=len(self.blocks):raise ValueError('block count')
        v=0;offset=0
        for c,w in zip(self.blocks,words):c.mask(w);v|=w<<offset;offset+=c.n
        return v
    def _rows(self,name):
        out=[];offset=0
        for c in self.blocks:out.extend(v<<offset for v in getattr(c,name));offset+=c.n
        return tuple(out)
    @property
    def sx(self):return self._rows('sx')
    @property
    def sz(self):return self._rows('sz')
    @property
    def lx(self):return self._rows('lx')
    @property
    def lz(self):return self._rows('lz')
    def syndrome(self,x,z):
        return tuple(c.syndrome(a,b) for c,a,b in zip(self.blocks,self.split(x),self.split(z)))
    def logical_masks(self,x,z):
        a=b=offset=0
        for c,u,v in zip(self.blocks,self.split(x),self.split(z)):
            lx,lz=c.logical_masks(u,v);a|=lx<<offset;b|=lz<<offset;offset+=c.k
        return a,b
    def branch(self,word):
        out=offset=0
        for c,w in zip(self.blocks,self.split(word)):
            v=c.branch(w)
            if v is None:return None
            out|=v<<offset;offset+=c.k
        return out

def _pack(word,sites):return sum(((word>>q)&1)<<i for i,q in enumerate(sites))
def _mask(sites):return sum(1<<q for q in sites)

class DirectSumCSSSector:
    """Product of arbitrary complex logical factors, with exact bounded merging.

    A cross-block gate merges only its incident factors, at most 16 active
    sites. Logical factors not involved remain separate. No SVD, approximation
    or claim for arbitrary 24-logical entanglement is made.
    """
    def __init__(self,code,active_groups=(),states=None,*,fixed_word=0):
        if not isinstance(code,DirectSumCSSCode):raise ValueError('direct-sum CSS code')
        groups=tuple(tuple(s) for s in active_groups)
        if any(not s or s!=tuple(sorted(set(s))) or len(s)>MAX_FACTOR_SITES for s in groups):
            raise ValueError('factor groups')
        sites=tuple(q for s in groups for q in s)
        if len(set(sites))!=len(sites) or any(type(q) is not int or not 0<=q<code.k for q in sites):raise ValueError('logical sites')
        if type(fixed_word) is not int or not 0<=fixed_word<1<<code.k or fixed_word&_mask(sites):raise ValueError('fixed word')
        if states is not None and len(states)!=len(groups):raise ValueError('factor state count')
        self.code=code;self.fixed_word=fixed_word;self.x=self.z=0;self.sign=1
        self.factors=[]
        for i,s in enumerate(groups):
            d=1<<len(s)
            if states is None:state=np.zeros(d,complex);state[0]=1
            else:state=np.array(states[i],np.complex128)
            if state.shape!=(d,) or not np.isfinite(state).all() or abs(float(np.vdot(state,state).real)-1)>1e-12:raise ValueError('normalized factor state')
            self.factors.append((s,state))

    @property
    def active_mask(self):return _mask(q for sites,_ in self.factors for q in sites)
    @property
    def logical_state_bytes(self):return sum(v.nbytes for _,v in self.factors)
    @property
    def support(self):
        count=self.code.basis_support
        for _,v in self.factors:count*=int(np.count_nonzero(v))
        return count
    def pauli(self,x=0,z=0):
        self.code.mask(x);self.code.mask(z)
        if parity(z,self.x):self.sign=-self.sign
        self.x^=x;self.z^=z
        return self
    def syndrome(self):return self.code.syndrome(self.x,self.z)
    def canonicalize(self):
        if not (self.x or self.z or self.sign!=1):return self
        if any(a or b for a,b in self.syndrome()):raise ValueError('pending syndrome')
        lx,lz=self.code.logical_masks(self.x,self.z)
        sign=self.sign*(-1 if parity(lz,self.fixed_word) else 1)
        for i,(sites,v) in enumerate(self.factors):
            a,b=_pack(lx,sites),_pack(lz,sites)
            if a or b:
                idx=np.arange(len(v),dtype=np.intp)
                phase=np.fromiter((-1 if parity(int(j),b) else 1 for j in idx),np.int8,count=len(idx))
                out=np.empty_like(v);out[idx^a]=v*phase;self.factors[i]=(sites,out)
        self.fixed_word^=lx&~self.active_mask
        if sign==-1:
            if self.factors:
                s,v=self.factors[0];self.factors[0]=(s,-v)
            else:
                q=0;v=np.zeros(2,complex);v[self.fixed_word&1]=-1
                self.fixed_word&=~1;self.factors.append(((q,),v))
        self.x=self.z=0;self.sign=1
        return self
    def correct(self,decoders):
        decoders=tuple(decoders)
        if len(decoders)!=len(self.code.blocks) or any(getattr(d,'code',None)!=c or not callable(getattr(d,'representative',None)) for d,c in zip(decoders,self.code.blocks)):raise ValueError('decoder mismatch')
        syn=self.syndrome();reps=[]
        # Complete validation before any frame/state mutation.
        for c,d,s in zip(self.code.blocks,decoders,syn):
            rep=d.representative(s)
            if rep is None:return None
            if type(rep) is not tuple or len(rep)!=2 or c.syndrome(*rep)!=s:raise ValueError('decoder returned inconsistent representative')
            reps.append(rep)
        self.pauli(self.code.join(tuple(a for a,_ in reps)),self.code.join(tuple(b for _,b in reps))).canonicalize()
        return syn
    def _merge(self,sites):
        used=[i for i,(s,_) in enumerate(self.factors) if set(s)&set(sites)]
        target=set(sites)
        for i in used:target.update(self.factors[i][0])
        if len(target)>MAX_FACTOR_SITES:raise ValueError('exact logical factor budget exceeded')
        self.canonicalize()
        # Canonicalization may add a one-site sign carrier to an all-fixed state.
        used=[i for i,(s,_) in enumerate(self.factors) if set(s)&set(sites)]
        if len(used)==1 and set(sites)<=set(self.factors[used[0]][0]):return used[0]
        old=();vec=np.ones(1,complex)
        for i in used:
            s,v=self.factors[i];vec=np.kron(v,vec);old+=s
        for q in sites:
            if q not in old:
                v=np.zeros(2,complex);v[(self.fixed_word>>q)&1]=1;vec=np.kron(v,vec);old+=(q,)
        new=tuple(sorted(old));perm=tuple(old[::-1].index(q) for q in new[::-1])
        vec=vec.reshape((2,)*len(new)).transpose(perm).reshape(-1).copy()
        self.factors=[f for i,f in enumerate(self.factors) if i not in used]
        self.fixed_word&=~_mask(new)
        self.factors.append((new,vec))
        return len(self.factors)-1
    def logical(self,u,sites):
        sites=tuple(sites)
        if not 1<=len(sites)<=2 or len(set(sites))!=len(sites) or any(type(q) is not int or not 0<=q<self.code.k for q in sites):raise ValueError('logical sites')
        u=np.asarray(u,complex);d=1<<len(sites)
        if u.shape!=(d,d) or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(d),rtol=0,atol=1e-12):raise ValueError('logical unitary')
        i=self._merge(sites);active,v=self.factors[i];n=len(active)
        axes=tuple(n-1-active.index(q) for q in reversed(sites));perm=axes+tuple(q for q in range(n) if q not in axes)
        work=v.reshape((2,)*n).transpose(perm).reshape(d,-1)
        out=(u@work).reshape((2,)*n).transpose(tuple(np.argsort(perm))).reshape(-1).copy()
        self.factors[i]=(active,out);return self
    def logical_amplitude(self,word):
        if type(word) is not int or not 0<=word<1<<self.code.k:raise ValueError('logical mask domain')
        if self.x or self.z or self.sign!=1:raise ValueError('canonicalize frame before logical query')
        if word&~self.active_mask!=self.fixed_word:return 0j
        out=1+0j
        for sites,v in self.factors:out*=v[_pack(word,sites)]
        return complex(out)
    def amplitude(self,index):
        self.code.mask(index);word=index^self.x;branch=self.code.branch(word)
        if branch is None or branch&~self.active_mask!=self.fixed_word:return 0j
        v=complex(self.sign*(-1 if parity(word,self.z) else 1))*2.**(-sum(len(c.sx) for c in self.code.blocks)/2)
        for sites,state in self.factors:v*=state[_pack(branch,sites)]
        return complex(v)
    def logical_state(self,*,max_sites=MAX_FACTOR_SITES):
        """Bounded full-logical materialization, not physical amplitudes."""
        if type(max_sites) is not int or not 1<=max_sites<=MAX_FACTOR_SITES or self.code.k>max_sites:raise ValueError('full logical expansion budget')
        if self.x or self.z or self.sign!=1:raise ValueError('canonical frame required')
        return np.array([self.logical_amplitude(i) for i in range(1<<self.code.k)])
