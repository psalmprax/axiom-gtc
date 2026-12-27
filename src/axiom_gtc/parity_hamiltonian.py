"""Parity-sector Hamiltonian powers and exponential evolution.

Every Pauli term flips a known X mask. Its linear span over GF(2)
defines an invariant affine basis sector for computational-basis input.
Numerical Hermitian exponentiation stays in that exact sector. A
commuting CSS specialization retains independent X-flip factors and
computes exact integer H^k amplitudes by a parity-constrained
multinomial recurrence. No arbitrary Hamiltonian is assumed separable.
"""
from dataclasses import dataclass
from math import comb,isfinite
import cmath
import numpy as np


def _span(masks):
    pivots={}
    for mask in masks:
        v=mask
        for q,r in sorted(pivots.items(),reverse=True):
            if v>>q&1:v^=r
        if v:pivots[v.bit_length()-1]=v
    return tuple(r for _,r in sorted(pivots.items(),reverse=True))


def _coordinates(mask,basis):
    v=mask;word=0
    for i,r in enumerate(basis):
        if v>>(r.bit_length()-1)&1:v^=r;word|=1<<i
    return None if v else word


def _nullspace(rows,n):
    basis=_span(rows);piv={r.bit_length()-1:r for r in basis};free=((1<<n)-1)^sum(1<<q for q in piv)
    out=[]
    while free:
        bit=free&-free;free^=bit;v=bit
        for q,r in sorted(piv.items()):
            if (r&v).bit_count()&1:v|=1<<q
        out.append(v)
    return tuple(out)


def _chiral(xs,n):
    """Solve q·x=1 for all terms; zero/diagonal term makes this impossible."""
    piv={}
    for x in xs:
        b=1
        for q,(r,t) in sorted(piv.items(),reverse=True):
            if x>>q&1:x^=r;b^=t
        if not x:
            if b:return None
            continue
        piv[x.bit_length()-1]=(x,b)
    v=0
    for q,(r,b) in sorted(piv.items()):
        if ((r&v).bit_count()&1)^b:v|=1<<q
    return v


@dataclass(frozen=True)
class Term:
    coefficient: float
    x:int
    z:int


def _terms(n,terms):
    if type(n) is not int or not 1<=n<=256:raise ValueError('Hamiltonian width')
    merged={}
    for t in terms:
        a,x,z=t if not isinstance(t,Term) else (t.coefficient,t.x,t.z)
        if type(a) not in (int,float) or not isfinite(a) or any(type(v) is not int or not 0<=v<1<<n for v in (x,z)):
            raise ValueError('Hermitian Pauli term')
        merged[x,z]=merged.get((x,z),0)+a
    return tuple(Term(a,x,z) for (x,z),a in merged.items() if a)


class ParitySectorHamiltonian:
    def __init__(self,n,terms,initial=0,*,max_dimension=4096):
        self.n=n;self.terms=_terms(n,terms)
        if type(initial) is not int or not 0<=initial<1<<n or type(max_dimension) is not int or not 1<=max_dimension<=4096:
            raise ValueError('sector bounds')
        self.initial=initial;self.basis=_span(t.x for t in self.terms)
        self.parity_checks=_nullspace((t.x for t in self.terms),n)
        self.chiral_mask=_chiral((t.x for t in self.terms),n) if self.terms else None
        self.dimension=1<<len(self.basis)
        if self.dimension>max_dimension:raise ValueError('parity sector dimension cap')
        words=[initial]
        for x in self.basis:words += [y^x for y in words]
        self.words=tuple(words);self._index={w:i for i,w in enumerate(words)}
        self._matrix=None;self._eig=None

    def certificate(self):
        return {'qubits':self.n,'x_flip_basis':list(self.basis),'conserved_z_parities':list(self.parity_checks),
                'sector_parity_bits':[(m&self.initial).bit_count()&1 for m in self.parity_checks],
                'chiral_z_mask':self.chiral_mask,'sector_dimension':self.dimension,'dense_dimension':1<<self.n}

    def _state(self,state):
        if state is None:
            v=np.zeros(self.dimension,complex);v[0]=1;return v
        v=np.asarray(state,complex)
        if v.shape!=(self.dimension,) or not np.isfinite(v).all():raise ValueError('sector state')
        return v

    def apply(self,state):
        v=self._state(state);out=np.zeros_like(v)
        for t in self.terms:
            phase=(1j)**((t.x&t.z).bit_count()%4)
            dest=np.fromiter((self._index[w^t.x] for w in self.words),dtype=np.intp,count=self.dimension)
            sign=np.fromiter((1-2*((w&t.z).bit_count()&1) for w in self.words),dtype=np.int8,count=self.dimension)
            out[dest]+=t.coefficient*phase*sign*v
        return out

    def matrix(self):
        if self._matrix is None:
            h=np.zeros((self.dimension,self.dimension),complex)
            src=np.arange(self.dimension)
            for t in self.terms:
                phase=(1j)**((t.x&t.z).bit_count()%4)
                dest=np.fromiter((self._index[w^t.x] for w in self.words),dtype=np.intp,count=self.dimension)
                sign=np.fromiter((1-2*((w&t.z).bit_count()&1) for w in self.words),dtype=np.int8,count=self.dimension)
                h[dest,src]+=t.coefficient*phase*sign
            if not np.allclose(h,h.conj().T,rtol=0,atol=1e-14):raise AssertionError('Hermitian sector')
            self._matrix=h
        return self._matrix

    def exponential(self,t,*,imaginary=False,state=None):
        if type(t) not in (float,int) or not isfinite(t):raise ValueError('evolution parameter')
        v=self._state(state)
        if self._eig is None:self._eig=np.linalg.eigh(self.matrix())
        eig,u=self._eig
        if imaginary and max(abs(t*eig),default=0)>700:raise ValueError('imaginary exponential overflow cap')
        weights=np.exp((-t if imaginary else -1j*t)*eig)
        return u@(weights*(u.conj().T@v))

    def power(self,k,state=None):
        if type(k) is not int or not 0<=k<=128:raise ValueError('power budget')
        v=self._state(state)
        for _ in range(k):v=self.apply(v)
        return v

    def amplitude(self,sector_state,word):
        if type(word) is not int or not 0<=word<1<<self.n:raise ValueError('basis index')
        v=self._state(sector_state);i=self._index.get(word)
        return 0j if i is None else complex(v[i])


class CommutingCSSExponential:
    """Independent pure-X flips plus commuting diagonal Z energy.

    For a selected basis word, all Z-term eigenvalues are constant in
    the reachable affine sector. Each independent X term gives a
    two-coefficient factor. This is a conservative exact structural
    admission, not a low-rank approximation.
    """
    def __init__(self,n,terms,initial=0):
        self.n=n;self.terms=_terms(n,terms);self.initial=initial
        if type(initial) is not int or not 0<=initial<1<<n:raise ValueError('basis word')
        if any(t.x and t.z for t in self.terms):raise ValueError('mixed Pauli not CSS product')
        self.X=tuple(t for t in self.terms if t.x);self.Z=tuple(t for t in self.terms if not t.x)
        if any((a.x&b.z).bit_count()&1 for a in self.X for b in self.Z):
            raise ValueError('noncommuting CSS generators')
        if len(_span(t.x for t in self.X))!=len(self.X):raise ValueError('dependent X flips')
        # Preserve the input generator coordinate order; elimination tracks
        # exact XOR combinations of those independent original directions.
        self._piv={}
        for i,t in enumerate(self.X):
            v=t.x;combination=1<<i
            for q,(r,a) in sorted(self._piv.items(),reverse=True):
                if v>>q&1:v^=r;combination^=a
            self._piv[v.bit_length()-1]=(v,combination)
        self.energy=sum(t.coefficient*(1-2*((initial&t.z).bit_count()&1)) for t in self.Z)

    def coordinates(self,word):
        if type(word) is not int or not 0<=word<1<<self.n:raise ValueError('basis word')
        v=word^self.initial;bits=0
        for q,(r,a) in sorted(self._piv.items(),reverse=True):
            if v>>q&1:v^=r;bits^=a
        return None if v else bits

    def certificate(self):
        return {'qubits':self.n,'independent_x_masks':[t.x for t in self.X],
            'diagonal_constant_energy':self.energy,'support_dimension':1<<len(self.X),
            'stored_factor_coefficients':2*len(self.X),'commuting_z_terms':len(self.Z)}

    def exponential_amplitude(self,word,t,*,imaginary=False):
        if type(t) not in (int,float) or not isfinite(t):raise ValueError('evolution time')
        y=self.coordinates(word)
        if y is None:return 0j
        if imaginary and abs(t)*(abs(self.energy)+sum(abs(x.coefficient) for x in self.X))>700:
            raise ValueError('imaginary exponential overflow cap')
        value=cmath.exp((-t if imaginary else -1j*t)*self.energy)
        for j,g in enumerate(self.X):
            a=t*g.coefficient
            value*=(-np.sinh(a) if y>>j&1 else np.cosh(a)) if imaginary else (-1j*np.sin(a) if y>>j&1 else np.cos(a))
        return complex(value)

    def power_amplitude(self,word,k):
        """Exact integer H^k coefficient via parity-constrained multinomial."""
        if type(k) is not int or not 0<=k<=128 or any(type(t.coefficient) is not int for t in self.terms):
            raise ValueError('exact integer power domain')
        y=self.coordinates(word)
        if y is None or y.bit_count()>k:return 0
        if self.energy==0 and (y.bit_count()^k)&1:return 0
        dp=[1]+[0]*k
        for j,g in enumerate((*self.X,Term(self.energy,0,0))):
            parity=(y>>j)&1 if j<len(self.X) else None
            new=[0]*(k+1)
            for d,value in enumerate(dp):
                if not value:continue
                for a in range(k-d+1):
                    if parity is not None and a&1!=parity:continue
                    new[d+a]+=value*comb(d+a,a)*g.coefficient**a
            dp=new
        return dp[k]
