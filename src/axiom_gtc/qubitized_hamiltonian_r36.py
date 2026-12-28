"""Bounded coherent Pauli LCU/qubitization and certified affine-sector evolution.

This is a numerical classical simulation of explicitly defined quantum primitives;
no gate synthesis, noise model, or quantum speedup claim is implied. The GF(2)
certificate proves the invariant sector and exact signed Pauli contraction.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from fractions import Fraction
from typing import Iterable

import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import jv

Term = tuple[float, int, int]  # weight, Hermitian-Pauli X and Z masks
MAX_ELEMENTS = 1 << 23


def _basis(masks: Iterable[int]) -> tuple[int, ...]:
    pivots: dict[int, int] = {}
    for mask in masks:
        v = mask
        for i, b in sorted(pivots.items(), reverse=True):
            if v >> i & 1:
                v ^= b
        if v:
            pivots[v.bit_length() - 1] = v
    return tuple(pivots[i] for i in sorted(pivots, reverse=True))


def _coordinates(v: int, basis: tuple[int, ...]) -> int:
    coord = 0
    for j, b in enumerate(basis):
        if v & (1 << (b.bit_length() - 1)):
            v ^= b
            coord |= 1 << j
    if v:
        raise ValueError("mask not in certified span")
    return coord


def _word(coord: int, basis: tuple[int, ...], initial: int = 0) -> int:
    for j, b in enumerate(basis):
        if coord >> j & 1:
            initial ^= b
    return initial


def _parity(indices: np.ndarray, mask: int) -> np.ndarray:
    out = np.zeros(len(indices), dtype=np.int8)
    while mask:
        low = mask & -mask
        out ^= ((indices >> (low.bit_length() - 1)) & 1).astype(np.int8)
        mask ^= low
    return out


def _validate(n: int, terms: Iterable[Term], initial: int) -> tuple[Term, ...]:
    if type(n) is not int or not 1 <= n <= 256 or type(initial) is not int or not 0 <= initial < 1 << n:
        raise ValueError("invalid width/initial word")
    combined: dict[tuple[int,int], list[float]] = {}
    count=0
    for w, x, z in terms:
        count+=1
        if count>512 or type(w) not in (int,float) or not math.isfinite(w) or abs(w) > 2**53:
            raise ValueError("invalid real weight/term budget")
        if any(type(m) is not int or not 0 <= m < 1 << n for m in (x,z)):
            raise ValueError("invalid Pauli mask")
        if w:
            combined.setdefault((x,z),[]).append(w)
    result=[]
    for (x,z),weights in sorted(combined.items()):
        exact=sum((Fraction(w) for w in weights),Fraction(0))
        if not exact:
            continue
        merged=float(exact)
        if Fraction(merged)==exact and abs(merged)<=2**53:
            result.append((merged,x,z))
        else:
            # Keep original signed summands when a merged IEEE value would
            # lose exactness. This is safe even if it increases LCU width.
            result.extend((w,x,z) for w in sorted(weights))
    return tuple(result)


@dataclass(frozen=True)
class GeometryCertificate:
    n: int
    initial: int
    basis: tuple[int, ...]
    original: tuple[Term, ...]
    # (weight, x, z, sign); sign is exact ±1 in Hermitian Pauli convention.
    reduced: tuple[tuple[float,int,int,int], ...]


def build_certificate(n: int, terms: Iterable[Term], initial: int, rank_cap: int = 12) -> GeometryCertificate:
    original = _validate(n, terms, initial)
    if type(rank_cap) is not int or not 0 <= rank_cap <= 20:
        raise ValueError("invalid rank cap")
    basis = _basis(x for _, x, _ in original)
    if len(basis) > rank_cap:
        raise ValueError("sector rank exceeds cap")
    reduced = []
    for w,x,z in original:
        xx = _coordinates(x,basis)
        zz = sum(((b&z).bit_count() & 1) << j for j,b in enumerate(basis))
        delta = ((x&z).bit_count()-(xx&zz).bit_count()) % 4
        if delta & 1:
            raise AssertionError("symplectic parity mismatch")
        sign = (-1)**(((initial&z).bit_count() + delta//2) & 1)
        reduced.append((w,xx,zz,sign))
    return GeometryCertificate(n,initial,basis,original,tuple(reduced))


def verify_certificate(cert: GeometryCertificate, n: int, terms: Iterable[Term], initial: int) -> bool:
    """Independent exact GF(2) rank/action check bound to supplied Hamiltonian."""
    try:
        original = _validate(n,terms,initial)
        if (cert.n,cert.initial,cert.original)!=(n,initial,original):
            return False
        if len(cert.basis)>20 or len(cert.reduced)!=len(original):
            return False
        pivots = set()
        for b in cert.basis:
            if type(b) is not int or not 0 < b < 1<<n or b.bit_length() in pivots:
                return False
            pivots.add(b.bit_length())
        if tuple(sorted((b.bit_length() for b in cert.basis),reverse=True))!=tuple(b.bit_length() for b in cert.basis):
            return False
        # All original X masks map into span; equal rank proves no inflated basis.
        # Independently eliminate original columns by a highest-bit pivot map.
        check_pivots={}
        for _, x, _ in original:
            v=x
            while v:
                i=v.bit_length()-1
                if i not in check_pivots:
                    check_pivots[i]=v
                    break
                v^=check_pivots[i]
        independent_rank=len(check_pivots)
        if independent_rank != len(cert.basis):
            return False
        for (w,x,z),(rw,xx,zz,s) in zip(original,cert.reduced,strict=True):
            if w!=rw or type(xx) is not int or type(zz) is not int or not 0<=xx<1<<len(cert.basis) or not 0<=zz<1<<len(cert.basis) or s not in (-1,1):
                return False
            if _word(xx,cert.basis)!=x:
                return False
            # Compare original and reduced phase at origin and on every coordinate generator.
            for k in (0,*(1<<j for j in range(len(cert.basis)))):
                source=_word(k,cert.basis,initial)
                original_phase=((x&z).bit_count()+2*(source&z).bit_count())%4
                reduced_phase=((xx&zz).bit_count()+2*(k&zz).bit_count()+2*(s==-1))%4
                if original_phase!=reduced_phase:
                    return False
        return True
    except (ValueError,TypeError,AttributeError):
        return False


class QubitizedHamiltonian:
    """Sector-coordinate Pauli LCU with exact coherent walk and QPE semantics."""
    def __init__(self,n:int,terms:Iterable[Term],initial:int=0,*,rank_cap:int=12,element_cap:int=MAX_ELEMENTS):
        if type(element_cap) is not int or not 1<=element_cap<=MAX_ELEMENTS:
            raise ValueError("element cap")
        self.cert=build_certificate(n,terms,initial,rank_cap)
        if not verify_certificate(self.cert,n,self.cert.original,initial):
            raise AssertionError("sector certificate failed")
        self.dim=1<<len(self.cert.basis)
        self.alpha=math.fsum(abs(t[0]) for t in self.cert.original)
        if not self.alpha:
            raise ValueError("zero Hamiltonian has no nonzero LCU normalization")
        self.label_qubits=(len(self.cert.reduced)-1).bit_length()
        self.labels=1<<self.label_qubits
        self.element_cap=element_cap
        if self.labels*self.dim>element_cap:
            raise ValueError("LCU state allocation cap")
        self.signal=np.zeros(self.labels)
        self.signal[:len(self.cert.reduced)]=np.sqrt([abs(t[0])/self.alpha for t in self.cert.reduced])
        idx=np.arange(self.dim,dtype=np.intp)
        self._dest=np.broadcast_to(idx,(self.labels,self.dim)).copy()
        self._phase=np.ones((self.labels,self.dim),complex)
        for j,(w,x,z,s) in enumerate(self.cert.reduced):
            self._dest[j]=idx^x
            self._phase[j]=math.copysign(1,w)*s*(1j)**((x&z).bit_count()%4)*(1-2*_parity(idx,z))
        # SELECT is Hermitian unitary: phase(i)*phase(i xor x)=1.
        if not np.all(self._dest[np.arange(self.labels)[:,None],self._dest]==idx) or not np.allclose(self._phase*self._phase[np.arange(self.labels)[:,None],self._dest],1,atol=1e-14,rtol=0):
            raise AssertionError("SELECT is not an involution")

    def contracted_lcu(self) -> tuple[QubitizedHamiltonian,np.ndarray]:
        """Coalesce equal reduced Pauli words exactly as dyadic rationals.

        Only a certified coordinate sector is retained; not ambient equivalence.
        Every coefficient must be representable as a float exactly, otherwise
        refuse the route rather than silently round the block encoding.
        """
        sums: dict[tuple[int,int],Fraction]={}
        for w,x,z,s in self.cert.reduced:
            sums[x,z]=sums.get((x,z),Fraction(0))+s*Fraction(w)
        terms=[]
        for (x,z),f in sums.items():
            if not f:
                continue
            w=float(f)
            if not math.isfinite(w) or Fraction(w)!=f:
                raise ValueError("contracted coefficient is not exactly representable")
            terms.append((w,x,z))
        # If contraction itself loses rank, a multi-coset input route would be
        # required. Refuse rather than dropping arbitrary state components.
        rank=len(self.cert.basis)
        if not rank:
            raise ValueError("contracted zero-rank register requires scalar route")
        engine=QubitizedHamiltonian(rank,terms,rank_cap=rank,element_cap=self.element_cap)
        if engine.dim!=self.dim:
            raise ValueError("contracted rank changed; multi-coset route required")
        # Map its new coordinate ordering back to the original coordinates.
        mapping=np.fromiter((_word(k,engine.cert.basis) for k in range(engine.dim)),dtype=np.intp)
        return engine,mapping

    def state(self,v:np.ndarray|None=None)->np.ndarray:
        if v is None:
            v=np.zeros(self.dim,complex);v[0]=1
        v=np.asarray(v,complex)
        if v.shape!=(self.dim,) or not np.isfinite(v).all():
            raise ValueError("invalid sector state")
        return v

    def lift(self,v:np.ndarray)->np.ndarray:
        return self.signal[:,None]*self.state(v)[None,:]

    def project(self,v:np.ndarray)->np.ndarray:
        return self.signal@v

    def select(self,v:np.ndarray)->np.ndarray:
        v=np.asarray(v,complex)
        if v.shape!=(self.labels,self.dim):
            raise ValueError("walk state shape")
        out=np.empty_like(v)
        out[np.arange(self.labels)[:,None],self._dest]=self._phase*v
        return out

    def walk(self,v:np.ndarray)->np.ndarray:
        selected=self.select(v)
        return 2*self.signal[:,None]*self.project(selected)[None,:]-selected

    def h_apply(self,v:np.ndarray)->np.ndarray:
        v=self.state(v)
        out=np.zeros(self.dim,complex)
        for j,(w,*_) in enumerate(self.cert.reduced):
            out[self._dest[j]]+=abs(w)*self._phase[j]*v
        return out

    def sparse(self):
        nnz=len(self.cert.reduced)
        indices=np.tile(np.arange(self.dim,dtype=np.intp),nnz)
        data=np.vstack([abs(t[0])*self._phase[j] for j,t in enumerate(self.cert.reduced)])
        return coo_matrix((data.ravel(),(self._dest[:nnz].ravel(),indices)),shape=(self.dim,self.dim)).tocsr()

    def qpe(self,v:np.ndarray,phase_qubits:int)->np.ndarray:
        """Exact coherent control-power equivalent; return joint k,label,sector state.

        Uniform phase-register preparation and controlled W^(2^j) yields
        M^-1/2 sum_k |k> W^k |G>|v>. The normalized inverse QFT is FFT/M.
        """
        if type(phase_qubits) is not int or not 1<=phase_qubits<=16:
            raise ValueError("phase register range")
        m=1<<phase_qubits
        if m*self.labels*self.dim>self.element_cap:
            raise ValueError("QPE register allocation cap")
        joint=np.empty((m,self.labels,self.dim),complex)
        joint[0]=self.lift(v)
        for k in range(1,m):
            joint[k]=self.walk(joint[k-1])
        return np.fft.fft(joint,axis=0)/m

    def energy_grid(self,phase_qubits:int)->np.ndarray:
        return self.alpha*np.cos(2*np.pi*np.arange(1<<phase_qubits)/(1<<phase_qubits))

    def resource(self,phase_qubits:int)->dict:
        return {"ambient_system_qubits":self.cert.n,"sector_simulated_qubits":len(self.cert.basis),"label_qubits":self.label_qubits,"phase_qubits":phase_qubits,"uncompressed_logical_qubits":self.cert.n+self.label_qubits+phase_qubits,"select_reflection_calls":(1<<phase_qubits)-1,"joint_state_complex_elements":(1<<phase_qubits)*self.labels*self.dim,"alpha":self.alpha,"sector_dimension":self.dim,"ambient_dimension":1<<self.cert.n}

    def chebyshev(self,v:np.ndarray,t:float,tol:float=1e-12,max_degree:int=1024)->tuple[np.ndarray,dict]:
        v=self.state(v)
        if not math.isfinite(t) or not 0<tol<1 or type(max_degree) is not int or not 0<=max_degree<=1024:
            raise ValueError("time/tolerance/budget")
        z=self.alpha*t
        degree,tail=chebyshev_degree(z,tol,max_degree)
        prev=v.copy()
        out=jv(0,z)*prev
        if degree:
            cur=self.h_apply(prev)/self.alpha
            out=out+2*(-1j)*jv(1,z)*cur
            for k in range(2,degree+1):
                nxt=2*self.h_apply(cur)/self.alpha-prev
                out+=2*(-1j)**k*jv(k,z)*nxt
                prev,cur=cur,nxt
        return out,{"degree":degree,"analytical_tail_bound":tail*float(np.linalg.norm(v)),"z":z,"matrix_vector_calls":degree}


def chebyshev_degree(z:float,tol:float,max_degree:int)->tuple[int,float]:
    """Real Bessel |J_k(z)| <= (|z|/2)^k/k!, geometric tail for k>=d+1.

    Analytical truncation bound evaluated in float; rounding errors of recurrence
    and special functions are not included. Fail closed if budget exhausted.
    """
    a=abs(z)/2
    if not math.isfinite(a):
        raise ValueError("scaled time nonfinite")
    if not a:
        return 0,0.0
    for d in range(max_degree+1):
        ratio=a/(d+2)
        if ratio>=1:
            continue
        logbound=math.log(2)+(d+1)*math.log(a)-math.lgamma(d+2)-math.log1p(-ratio)
        if logbound<=math.log(tol):
            return d,math.exp(logbound)*(1+1e-12)
    raise ValueError("Chebyshev degree budget exhausted")
