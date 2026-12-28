"""Bounded QSP phase synthesis and explicit QSVT ridge-filter simulation.

Conventions: W(x) = [[x, i sqrt(1-x²)], [i sqrt(1-x²), x]],
Z(phi) = diag(exp(i phi), exp(-i phi)).
The selected signal block is the real part of U00, obtained coherently
by adding one ancilla and multiplexing U and its complex conjugate.
An oracle is built here using a spectral square root, not supplied by
hardware. All resource results count that cost separately.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.polynomial import chebyshev as cheb
from numpy.polynomial import polynomial as poly


def ridge_function(x, lam=0.1):
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError("positive regularization required")
    x = np.asarray(x)
    return 1.6 * math.sqrt(lam) * x / (x*x + lam)


def ridge_coefficients(degree, lam=0.1):
    """Fixed 2048-point Chebyshev interpolation and truncate odd coefficients."""
    if type(degree) is not int or degree < 1 or degree > 63 or degree % 2 != 1:
        raise ValueError("supported odd polynomial degree is 1..63")
    n = 2048
    theta = (np.arange(n)+0.5)*np.pi/n
    y = ridge_function(np.cos(theta), lam)
    co = np.array([2/n*np.sum(y*np.cos(k*theta)) if k%2 else 0
                   for k in range(degree+1)])
    return co


def validate_polynomial(coefficients, *, bound=1.0, samples=32769):
    """Validate parity/norm by derivative bound plus sampled values.

    |T_k'| <= k². The grid maximum plus L*grid radius bounds the
    exact polynomial on [-1,1], up to binary64 evaluation rounding.
    A conservative 1e-12 margin covers this bounded-degree diagnostic;
    this is not interval arithmetic/formal proof.
    """
    c = np.asarray(coefficients,dtype=float)
    if c.ndim!=1 or not 2 <= len(c) <= 64 or not np.isfinite(c).all():
        raise ValueError("finite bounded-degree coefficients required")
    d = len(c)-1
    if np.max(np.abs(c[(d+1)%2::2])) > 1e-13:
        raise ValueError("QSP requires definite parity matching degree")
    if type(samples) is not int or samples < 2:
        raise ValueError("invalid grid")
    x=np.linspace(-1,1,samples)
    upper=float(np.max(np.abs(cheb.chebval(x,c)))+
                np.sum(np.arange(len(c))**2*np.abs(c))/(samples-1)+1e-12)
    if upper > bound:
        raise ValueError("polynomial violates admitted norm bound")
    return upper


def _phases(phases):
    p=np.asarray(phases,dtype=float)
    if p.ndim!=1 or len(p)<2 or len(p)>64 or not np.isfinite(p).all():
        raise ValueError("invalid finite phase sequence")
    return p


def scalar_unitary(x, phases):
    """Evaluate every 2x2 unitary by genuine alternating oracle and phase gates."""
    p=_phases(phases)
    x=np.asarray(x,dtype=float)
    if not np.isfinite(x).all() or np.max(np.abs(x),initial=0)>1+1e-12:
        raise ValueError("signal outside [-1,1]")
    x=np.clip(x,-1,1);s=np.sqrt(np.maximum(0,1-x*x))
    shape=x.shape+(2,2)
    U=np.zeros(shape,complex);U[...,0,0]=np.exp(1j*p[0]);U[...,1,1]=np.exp(-1j*p[0])
    W=np.empty(shape,complex)
    W[...,0,0]=W[...,1,1]=x
    W[...,1,0]=W[...,0,1]=1j*s
    for a in p[1:]:
        U=U@W
        U[...,0]*=np.exp(1j*a);U[...,1]*=np.exp(-1j*a)
    return U


def polynomial_from_phases(phases):
    """Independent coefficient extraction using the P,Q polynomial recurrence."""
    a=_phases(phases)
    P=np.array([np.exp(1j*a[0])]);Q=np.array([0j])
    for phi in a[1:]:
        P,Q=(poly.polysub(poly.polymul([0,1],P),poly.polymul([1,0,-1],Q))*np.exp(1j*phi),
             poly.polyadd(P,poly.polymul([0,1],Q))*np.exp(-1j*phi))
    out=cheb.poly2cheb(P.real)
    return np.pad(out,(0,len(a)-len(out)))


@dataclass(frozen=True)
class PhaseSolution:
    phases: np.ndarray
    norm_upper: float
    coefficient_l1_error: float
    grid_error: float
    evaluations: int
    attempts: int


def synthesize(coefficients, *, seed=361227, restarts=6, max_nfev=1200,
               residual_tolerance=1e-9):
    """Numerical phase synthesis; fail closed if the independent controls fail.

    Symmetric phases solve Re(U00) at positive Chebyshev abscissae.
    A real-part extraction is necessary: U00 itself is generally complex.
    """
    from scipy.optimize import least_squares
    c=np.asarray(coefficients,dtype=float)
    norm_upper=validate_polynomial(c)
    d=len(c)-1
    if d%2!=1:
        raise ValueError("this bounded synthesizer supports odd-degree QSP only")
    m=(d+1)//2
    x=np.cos((np.arange(2*m)+0.5)*np.pi/(4*m))
    target=cheb.chebval(x,c)
    rng=np.random.default_rng(seed)
    total=0
    best=float('inf')
    for attempt in range(restarts):
        def expand(z):return np.concatenate([z,z[::-1]])
        def residual(z):return scalar_unitary(x,expand(z))[...,0,0].real-target
        z=np.zeros(m);z[0]=np.pi/4
        if attempt:
            z+=rng.normal(0,0.2*attempt,m)
        fit=least_squares(residual,z,max_nfev=max_nfev,ftol=1e-12,gtol=1e-12,xtol=1e-12)
        total+=fit.nfev
        phases=expand(fit.x)
        fit_error=float(np.max(np.abs(residual(fit.x))))
        best=min(best,fit_error)
        if fit_error<=residual_tolerance:
            xgrid=np.linspace(-1,1,32769)
            grid_error=float(np.max(np.abs(scalar_unitary(xgrid,phases)[...,0,0].real-cheb.chebval(xgrid,c))))
            coeff_error=float(np.sum(np.abs(polynomial_from_phases(phases)-c)))
            if max(grid_error,coeff_error)<1e-8:
                return PhaseSolution(phases,norm_upper,coeff_error,grid_error,total,attempt+1)
    raise ValueError(f"phase synthesis was not admitted; best interpolation residual {best:.3e}")


def dilation(matrix):
    m=np.asarray(matrix,dtype=float)
    if m.ndim!=2 or min(m.shape)<1 or not np.isfinite(m).all():
        raise ValueError("finite rectangular matrix required")
    a,b=m.shape
    return np.block([[np.zeros((a,a)),m],[m.T,np.zeros((b,b))]])


def _hermitian_signal(H):
    H=np.asarray(H)
    if (H.ndim!=2 or H.shape[0]!=H.shape[1] or H.shape[0]<1 or
        not np.isfinite(H).all() or np.iscomplexobj(H) or
        not np.allclose(H,H.T,atol=1e-12,rtol=0)):
        raise ValueError("finite real symmetric signal required")
    eig,V=np.linalg.eigh(H)
    if np.max(np.abs(eig))>1+1e-12:
        raise ValueError("signal spectral norm exceeds one")
    eig=np.clip(eig,-1,1)
    sqrt=(V*np.sqrt(np.maximum(0,1-eig*eig)))@V.T
    return H,sqrt


def signal_oracle(H):
    """Construct explicit 2N × 2N Hermitian-signal unitary."""
    H,S=_hermitian_signal(H)
    return np.block([[H,1j*S],[1j*S,H]])


def phase_sequence_matrix(H, phases):
    """Explicit matrix phase sequence U=Z(phi0) W(H) ... W(H) Z(phid)."""
    W=signal_oracle(H); p=_phases(phases);n=len(H)
    U=np.diag(np.repeat([np.exp(1j*p[0]),np.exp(-1j*p[0])],n))
    for phi in p[1:]:
        U=U@W
        U[:,:n]*=np.exp(1j*phi)
        U[:,n:]*=np.exp(-1j*phi)
    return U


def coherent_extraction_matrix(H, phases):
    """Actual branch-H controlled U/U* branch-H; top-left block gives Re(U00)."""
    U=phase_sequence_matrix(H,phases)
    A=(U+U.conj())/2;B=(U-U.conj())/2
    return np.block([[A,B],[B,A]])


def chebyshev_action(H, coefficients, vector):
    """Strong classical matched-degree polynomial recurrence, no square root."""
    H=np.asarray(H);c=np.asarray(coefficients);v=np.asarray(vector)
    result=c[0]*v
    if len(c)==1:return result
    t0=v;t1=H@v;result=result+c[1]*t1
    for k in range(2,len(c)):
        t0,t1=t1,2*(H@t1)-t0
        result=result+c[k]*t1
    return result


@dataclass(frozen=True)
class SingularChart:
    left: np.ndarray
    singular: np.ndarray
    right: np.ndarray
    residual_norm: float
    scale: float

    @classmethod
    def from_matrix(cls,M,*,rank=None,residual_tolerance=1e-12):
        """Classically construct exact-rank singular chart, refuse omitted signal."""
        A=np.asarray(M,dtype=float)
        if A.ndim!=2 or min(A.shape)<1 or not np.isfinite(A).all():
            raise ValueError("finite rectangular matrix required")
        U,s,Vt=np.linalg.svd(A,full_matrices=False)
        if s[0]<=0:raise ValueError("zero matrix has trivial odd response")
        if rank is None:rank=len(s)
        if type(rank) is not int or not 1<=rank<=len(s):
            raise ValueError("invalid rank")
        residual=float(s[rank]/s[0]) if rank<len(s) else 0.0
        if residual>residual_tolerance:
            raise ValueError("omitted singular subspace exceeds tolerance")
        return cls(U[:,:rank],s[:rank]/s[0],Vt[:rank].T,residual,float(s[0]))

    def ridge_action(self, rhs, phases):
        """Apply actual two-dimensional signal phase sequences in singular sectors.

        The signed dilation eigenvectors are (u_j,+/-v_j)/sqrt(2);
        odd selected polynomial maps left to right with coefficient p(s_j).
        Classical isometries project/reconstruct; their costs are not free.
        """
        p=_phases(phases)
        if (len(p)-1)%2!=1:
            raise ValueError("ridge dilation requires odd phase degree")
        b=np.asarray(rhs,dtype=float)
        if b.ndim not in (1,2) or b.shape[0]!=self.left.shape[0] or not np.isfinite(b).all():
            raise ValueError("invalid RHS shape")
        up=scalar_unitary(self.singular,p)[...,0,0].real
        down=scalar_unitary(-self.singular,p)[...,0,0].real
        if np.max(np.abs(up+down))>1e-8:
            raise ValueError("non-odd singular response")
        w=(up-down)/2
        y=self.left.T@b
        return self.right@(w*y if y.ndim==1 else w[:,None]*y)
