"""Quantum-state decomposition and side-information discrimination.

Ensemble vectors are columns of a factor A, rho=A A*. Their squared norms
are the weights. This numerical implementation does not certify generic
mixed-mixed optimality or reduce a chemistry circuit's gate count.
"""
import numpy as np

def density_factor(rho, tol=1e-12):
    rho=np.asarray(rho,dtype=complex)
    if rho.ndim!=2 or rho.shape[0]!=rho.shape[1] or not np.isfinite(rho).all() or not np.allclose(rho,rho.conj().T,atol=tol,rtol=0) or abs(np.trace(rho)-1)>tol:
        raise ValueError('not a density matrix')
    w,u=np.linalg.eigh(rho)
    if w.min()<-tol:raise ValueError('nonpositive density matrix')
    keep=w>tol
    return u[:,keep]*np.sqrt(w[keep])[None,:]

def ensemble_metrics(rho,sigma,A,B):
    wa=np.sum(abs(A)**2,axis=0);wb=np.sum(abs(B)**2,axis=0)
    if np.any(wa<=0) or np.any(wb<=0):raise ValueError('zero ensemble vector')
    corr=abs(A.conj().T@B)**2/(wa[:,None]*wb[None,:])
    if corr.min()<-1e-10 or corr.max()>1+1e-10:raise ValueError('invalid overlaps')
    dot=float(np.trace(rho@sigma).real);W=wa[:,None]*wb[None,:]
    distance=float(np.sum(W*np.sqrt(np.maximum(0,1-corr))))
    upper=float(np.sqrt(max(0,1-dot)));base=float(np.sum(abs(np.linalg.eigvalsh(rho-sigma)))/2)
    return dict(reconstruction_error=float(max(np.linalg.norm(A@A.conj().T-rho),np.linalg.norm(B@B.conj().T-sigma))),
      states=[A.shape[1],B.shape[1]],mean_overlap=float(np.sum(W*corr)),overlap_variance=float(np.sum(W*(corr-dot)**2)),
      max_overlap_deviation=float(np.max(abs(corr-dot))),trace_distance=base,average_trace_distance=distance,
      upper_bound=upper,upper_gap=upper-distance,success_without_information=(1+base)/2,
      success_with_information=(1+distance)/2)

def _bloch(rho):
    return np.array([2*rho[0,1].real,-2*rho[0,1].imag,(rho[0,0]-rho[1,1]).real])
def _factor_at(r,d):
    # Intersect the chord r+t*d with the unit sphere; both endpoints pure.
    d=d/np.linalg.norm(d);h=float(r@d);disc=max(0,h*h+1-float(r@r))
    lo,hi=-h-np.sqrt(disc),-h+np.sqrt(disc)
    if hi-lo<1e-13:ends=[(1,r)]
    else:ends=[(hi/(hi-lo),r+lo*d),(-lo/(hi-lo),r+hi*d)]
    out=[]
    for p,s in ends:
        if p<=1e-14:continue
        x,y,z=s;mat=np.array([[1+z,x-1j*y],[x+1j*y,1-z]])/2
        w,u=np.linalg.eigh(mat);out.append(np.sqrt(p)*u[:,-1])
    return np.stack(out,axis=1)

def qubit_unbiased(rho,sigma):
    """Construct exact-in-math constant-overlap ensembles on common 2D support.

    Bloch chords u perpendicular s; v perpendicular r and u. All cross
    dot products equal r dot s, independently of chord weights.
    """
    r,s=_bloch(rho),_bloch(sigma)
    u=np.cross(r,s)
    if np.linalg.norm(u)<1e-12:
        a=s if np.linalg.norm(s)>1e-12 else r
        if np.linalg.norm(a)<1e-12:u=np.array([1.,0,0])
        else:u=np.cross(a,np.eye(3)[np.argmin(abs(a))])
    u/=np.linalg.norm(u);v=np.cross(r,u)
    if np.linalg.norm(v)<1e-12:v=np.cross(u,np.eye(3)[np.argmin(abs(u))])
    v/=np.linalg.norm(v)
    return _factor_at(r,u),_factor_at(s,v)

def _equalize(factor,observable,target):
    # H=A*(observable-target I)A is traceless. Diagonalize then mix with
    # a complex Hadamard matrix: all resulting diagonal entries are zero.
    h=factor.conj().T@(observable-target*np.eye(observable.shape[0]))@factor
    _,u=np.linalg.eigh((h+h.conj().T)/2)
    k=len(u);F=np.exp(2j*np.pi*np.outer(np.arange(k),np.arange(k))/k)/np.sqrt(k)
    return factor@u@F

def construct(rho,sigma,*,tol=1e-10):
    """Certified construction cases: common <=2D support or one pure state."""
    A,B=density_factor(rho),density_factor(sigma)
    rho,sigma=np.asarray(rho,complex),np.asarray(sigma,complex)
    if A.shape[1]==1:return A,_equalize(B,rho,float(np.trace(rho@sigma).real)),'PURE_VS_MIXED'
    if B.shape[1]==1:return _equalize(A,sigma,float(np.trace(rho@sigma).real)),B,'MIXED_VS_PURE'
    w,u=np.linalg.eigh(rho+sigma);support=u[:,w>tol]
    if support.shape[1]!=2:raise ValueError('generic mixed-mixed case not covered')
    a,b=qubit_unbiased(support.conj().T@rho@support,support.conj().T@sigma@support)
    return support@a,support@b,'COMMON_TWO_DIMENSIONAL_SUPPORT'

def optimize(rho,sigma,*,seed=23,sweeps=20):
    """Numerical coordinate search over unitary ensemble rotations.

    Pairwise Givens rotations conserve density reconstruction. Both angle
    and complex phase are explored. No assumption of exact saturation.
    """
    rho,sigma=np.asarray(rho,complex),np.asarray(sigma,complex)
    A,B=density_factor(rho),density_factor(sigma);initialA,initialB=A.copy(),B.copy()
    base=ensemble_metrics(rho,sigma,A,B)
    try:
        a,b,scope=construct(rho,sigma)
        return a,b,dict(scope=scope,baseline=base,optimized=ensemble_metrics(rho,sigma,a,b),iterations=0)
    except ValueError:pass
    rng=np.random.default_rng(seed)
    best=base['overlap_variance'];iters=0
    def loss(A,B):
        wa=np.sum(abs(A)**2,axis=0);wb=np.sum(abs(B)**2,axis=0)
        if min(wa.min(),wb.min())<=1e-16:return float('inf')
        C=abs(A.conj().T@B)**2;W=wa[:,None]*wb[None,:];d=float(np.trace(rho@sigma).real)
        return float(np.sum((C-d*W)**2/W))
    for k in range(sweeps):
        angles=(np.pi/4/(1+k//4),np.pi/8/(1+k//4))
        for which in rng.permutation(2):
            X=A if which==0 else B;rank=X.shape[1]
            pairs=[(i,j) for i in range(rank) for j in range(i+1,rank)]
            rng.shuffle(pairs)
            for i,j in pairs:
                original=X[:,[i,j]].copy();candidate=original
                for theta in angles:
                    for p in (0,np.pi/2,np.pi,3*np.pi/2):
                        c,s=np.cos(theta),np.sin(theta)*np.exp(1j*p)
                        U=np.array([[c,-s.conjugate()],[s,c]])
                        X[:,[i,j]]=original@U;value=loss(A,B);iters+=1
                        if value<best-1e-16:best=value;candidate=X[:,[i,j]].copy()
                X[:,[i,j]]=candidate
    final=ensemble_metrics(rho,sigma,A,B)
    if final['upper_gap']>base['upper_gap']:
        A,B,final=initialA,initialB,base
    return A,B,dict(scope='NUMERICAL_MIXED_MIXED',baseline=base,optimized=final,iterations=iters)
