"""Conservative exact-structure simulation of exchangeable finite-level sites.

The represented Hilbert subspace is the tensor product of normalized symmetric
occupation spaces for a partition of sites. Floating-point amplitudes are not
claimed to be exact; structural refinement is lossless by the multinomial identity.
Only explicitly admitted collective one-site unitaries and occupation-diagonal
phases are supported. No merging, truncation or arbitrary-unitary claim.
"""
from functools import lru_cache
from math import comb, factorial
from numbers import Integral, Real
import numpy as np


@lru_cache(maxsize=256)
def occupations(n, d):
    if d == 1:
        return ((n,),)
    return tuple((k,) + tail for k in range(n, -1, -1)
                 for tail in occupations(n-k, d-1))


def occupation_dimension(n, d):
    return comb(n+d-1, d-1)


def _multiplicity(a):
    result = factorial(sum(a))
    for k in a:
        result //= factorial(k)
    return result


def symmetric_power(u, n, max_matrix_entries=2_000_000):
    """Normalized Sym^n(U) via the creation/annihilation recurrence."""
    u = np.asarray(u, dtype=np.complex128)
    if u.ndim != 2 or u.shape[0] != u.shape[1] or u.shape[0] < 2:
        raise ValueError("invalid local matrix")
    d = u.shape[0]
    if not np.all(np.isfinite(u)) or not np.allclose(u.conj().T @ u, np.eye(d), rtol=0, atol=1e-12):
        raise ValueError("nonunitary local matrix")
    if n < 0 or occupation_dimension(n,d)**2 > max_matrix_entries:
        raise MemoryError("symmetric-power matrix budget")
    prev = np.ones((1,1), dtype=np.complex128)
    for k in range(1,n+1):
        a = np.asarray(occupations(k,d))
        lookup = {v:i for i,v in enumerate(occupations(k-1,d))}
        indices, factors = [], []
        for j in range(d):
            ix = np.flatnonzero(a[:,j])
            reduced = a[ix].copy()
            reduced[:,j] -= 1
            indices.append((ix,np.array([lookup[tuple(v)] for v in reduced])))
            factors.append(np.sqrt(a[ix,j]/k))
        out = np.zeros((len(a),len(a)), dtype=np.complex128)
        for i in range(d):
            ai,bi = indices[i]
            for j in range(d):
                aj,bj = indices[j]
                out[np.ix_(ai,aj)] += u[i,j]*factors[i][:,None]*factors[j][None,:]*prev[np.ix_(bi,bj)]
        prev = out
    return prev


class ProofGeometry:
    """Refine the site partition only when a supported instruction requires it."""
    def __init__(self,n,d=2,*,max_entries=2_000_000,max_matrix_entries=2_000_000):
        if not isinstance(n,Integral) or not isinstance(d,Integral) or n<1 or d<2:
            raise ValueError("positive site count and at least two local levels required")
        self.n,self.d=int(n),int(d)
        self.max_entries=int(max_entries)
        self.max_matrix_entries=int(max_matrix_entries)
        dim=occupation_dimension(n,d)
        if dim>max_entries: raise MemoryError("initial state budget")
        self.groups=[tuple(range(n))]
        self.state=np.zeros(dim,np.complex128)
        self.state[0]=1
        self.trace=[dim]
        self.splits=[]
        self._matrix_cache={}
        self.max_gate_matrix_entries=0

    def _sites(self,sites):
        a=tuple(sites)
        if not a or any(not isinstance(i,Integral) or not 0<=i<self.n for i in a) or len(set(a))!=len(a):
            raise ValueError("invalid site subset")
        return set(a)

    def refine(self,sites):
        """Preflight the whole refinement before performing any mutation."""
        selected=self._sites(sites)
        plan=[]
        total=1
        for g in self.groups:
            left=tuple(x for x in g if x in selected)
            right=tuple(x for x in g if x not in selected)
            plan.append((g,left,right))
            total*=occupation_dimension(len(left),self.d)*occupation_dimension(len(right),self.d)
        if total>self.max_entries: raise MemoryError("refined state budget")
        for g,left,right in plan:
            if not left or not right: continue
            axis=self.groups.index(g)
            a,b=occupations(len(left),self.d),occupations(len(right),self.d)
            lookup={v:i for i,v in enumerate(occupations(len(g),self.d))}
            index=np.empty((len(a),len(b)),np.intp); scale=np.empty(index.shape)
            for i,v in enumerate(a):
                for j,w in enumerate(b):
                    z=tuple(x+y for x,y in zip(v,w))
                    index[i,j]=lookup[z]
                    scale[i,j]=np.sqrt((_multiplicity(v)*_multiplicity(w))/_multiplicity(z))
            expanded=np.take(self.state,index,axis=axis)
            shape=(1,)*axis+scale.shape+(1,)*(self.state.ndim-axis-1)
            self.state=expanded*scale.reshape(shape)
            self.groups[axis:axis+1]=[left,right]
            self.splits.append((g,left,right))
        return selected

    def collective(self,sites,u):
        selected=self._sites(sites)
        u=np.asarray(u,dtype=np.complex128)
        if u.shape!=(self.d,self.d) or not np.all(np.isfinite(u)) or not np.allclose(u.conj().T@u,np.eye(self.d),rtol=0,atol=1e-12):
            raise ValueError("invalid/nonunitary local gate")
        # Reject resource overflow before structural mutation.
        for g in self.groups:
            k=len(selected.intersection(g))
            if k and occupation_dimension(k,self.d)**2>self.max_matrix_entries:
                raise MemoryError("symmetric-power matrix budget")
        self.refine(selected)
        for axis,g in enumerate(self.groups):
            if not set(g)<=selected: continue
            k=len(g); key=(k,u.tobytes())
            if key not in self._matrix_cache:
                self._matrix_cache[key]=symmetric_power(u,k,self.max_matrix_entries)
                # Reuse only within this instruction; no unbounded persistent cache.
            mat=self._matrix_cache[key]
            self.max_gate_matrix_entries=max(self.max_gate_matrix_entries,mat.size)
            self.state=np.moveaxis(np.tensordot(mat,self.state,axes=(1,axis)),0,axis)
        self._matrix_cache.clear()
        self.trace.append(self.state.size)

    def phase(self,sites,level,linear,quadratic):
        selected=self._sites(sites)
        if not isinstance(level,Integral) or not 0<=level<self.d or not isinstance(linear,Real) or not isinstance(quadratic,Real) or not np.isfinite(linear) or not np.isfinite(quadratic):
            raise ValueError("invalid occupation phase")
        self.refine(selected)
        k=0
        for i,g in enumerate(self.groups):
            if set(g)<=selected:
                counts=np.array([v[level] for v in occupations(len(g),self.d)])
                k=k+counts.reshape((1,)*i+(len(counts),)+(1,)*(len(self.groups)-i-1))
        self.state*=np.exp(1j*(linear*k+quadratic*k*(k-1)/2))
        self.trace.append(self.state.size)

    def apply(self,op):
        if op[0]=="collective": self.collective(*op[1:])
        elif op[0]=="phase": self.phase(*op[1:])
        else: raise ValueError("unsupported operation: no invariant certificate")

    def amplitudes(self, max_dense=100_000):
        """Diagnostic dense lift, not a simulator route for wide states."""
        if self.d**self.n>max_dense: raise MemoryError("dense diagnostic budget")
        shape=(self.d,)*self.n
        result=np.empty(shape,np.complex128)
        maps=[{v:i for i,v in enumerate(occupations(len(g),self.d))} for g in self.groups]
        for x in np.ndindex(shape):
            counts=[tuple(sum(x[s]==j for s in g) for j in range(self.d)) for g in self.groups]
            ix=tuple(m[v] for m,v in zip(maps,counts))
            mult=np.prod([_multiplicity(v) for v in counts],dtype=np.float64)
            result[x]=self.state[ix]/np.sqrt(mult)
        return result

    def canonical(self):
        order=sorted(range(len(self.groups)),key=lambda i:self.groups[i])
        return tuple(self.groups[i] for i in order),np.transpose(self.state,order)
