"""Finite quantum state discrimination game over modular phase transforms.

Number theory defines a family of noncommuting unitaries; Born probabilities
define measurement information; a Bayesian experiment planner chooses
probes with entropy or adversarial pair-separation objectives.
This is a finite simulated identification problem, not a physical
quantum advantage or a new general computation theorem.
"""
from functools import lru_cache
import itertools
import numpy as np


def _dft(n):
    k=np.arange(n);return np.exp(-2j*np.pi*np.outer(k,k)/n)/np.sqrt(n)


def _phase(n,a,b):
    x=np.arange(n)
    return np.exp(2j*np.pi*((a*x*x+b*x)%n)/n)


def _unitary_fft(n,a,b,c):
    # U = D(a,b) F D(c,0). The unknown parameters live in Z/nZ.
    eye=np.eye(n,dtype=complex)
    return _phase(n,a,b)[:,None]*np.fft.fft(_phase(n,c,0)[:,None]*eye,axis=0,norm='ortho')


def _unitary_independent(n,a,b,c):
    # Independent dense reference using literal modular exponents.
    U=np.empty((n,n),complex)
    for x in range(n):
        for y in range(n):
            angle=(a*x*x+b*x-x*y+c*y*y)%n
            U[x,y]=np.exp(2j*np.pi*angle/n)/np.sqrt(n)
    return U


def _probe_library(n):
    """Fixed finite probes and three measurement bases, no hidden label."""
    F=_dft(n);eye=np.eye(n,dtype=complex);probes=[]
    # Basis states alone, Fourier states and phase-coherent pairs.
    for i in (0,1,n//2):probes.append(('basis',i,eye[:,i]))
    for i in (0,1,2):probes.append(('fourier',i,F[:,i].conj()))
    for i,j in ((0,1),(0,2),(1,3),(0,n//2)):
        for phase in (1,1j):probes.append(('pair',i*2+n*j+int(phase==1j),(eye[:,i]+phase*eye[:,j])/np.sqrt(2)))
    measurements=(('Z',eye),('F',F),('chirp-F',F@np.diag(_phase(n,1,1))))
    return [(f'{kind}-{idx}/{measurement}',v,M) for kind,idx,v in probes for measurement,M in measurements]


def build_game(n,noise=.04):
    if n not in (7,8,11,12) or not 0<=noise<.5:raise ValueError("bounded regime")
    # Same per-parameter choices, avoiding automatic dimension bias from
    # a larger hypothesis count. Four choices each => 64 raw candidates.
    values=(0,1,2,3)
    labels=list(itertools.product(values,repeat=3))
    experiments=_probe_library(n)
    U=np.stack([_unitary_fft(n,*p) for p in labels])
    P=[];max_error=0.
    for name,v,M in experiments:
        states=U@v
        p=abs(states@M.T)**2
        # Uniform measurement corruption, same channel for every arm.
        p=(1-noise)*p+noise/n
        P.append(p)
        ref=np.array([abs(M@(_unitary_independent(n,*label)@v))**2 for label in labels])
        ref=(1-noise)*ref+noise/n
        max_error=max(max_error,float(np.max(abs(ref-p))))
    P=np.asarray(P,dtype=float) # experiments x labels x outcomes
    if max_error>2e-13 or np.max(abs(P.sum(-1)-1))>2e-13:raise ArithmeticError("independent oracle mismatch")
    # Equivalence under the entire allowed probe catalog. Never attempt
    # to identify labels that are observationally indistinguishable.
    groups=[];keep=[]
    for i,label in enumerate(labels):
        found=next((k for k,j in enumerate(keep) if np.max(abs(P[:,i]-P[:,j]))<1e-12),None)
        if found is None:keep.append(i);groups.append([label])
        else:groups[found].append(label)
    P=P[:,keep]
    return dict(n=n,noise=noise,labels=[labels[i] for i in keep],equivalence_groups=groups,
                experiments=[x[0] for x in experiments],probabilities=P,independent_max_error=max_error,
                affinity=np.einsum('eio,ejo->eij',np.sqrt(P),np.sqrt(P)),outcome_entropy=_entropy(P))


def _entropy(p):
    p=np.asarray(p);return -np.sum(np.where(p>0,p*np.log(np.maximum(p,1e-300)),0),axis=-1)


def experiment(game,policy,posterior,step):
    P=game['probabilities'];prior=np.asarray(posterior,float)
    if policy=='fixed':return step%len(P)
    mixture=np.einsum('eho,h->eo',P,prior)
    ig=_entropy(mixture)-np.einsum('eh,h->e',game['outcome_entropy'],prior)
    if policy=='information':return int(np.argmax(ig))
    if policy=='minimax':
        # Adversary chooses a still-plausible pair. Maximize its minimum
        # Hellinger separation; information gain breaks exact ties.
        H=np.flatnonzero(prior>=max(prior)*.05)
        if len(H)<2:return int(np.argmax(ig))
        i,j=np.triu_indices(len(H),1);worst=np.max(game['affinity'][:,H[i],H[j]],axis=1)
        return int(np.lexsort((-ig,worst))[0])
    if policy=='weighted-risk':
        # Posterior-weighted expected pair confusion after a measurement.
        # Minimize a quadratic Bayes-risk surrogate with Born affinities.
        risk=np.einsum('eij,i,j->e',game['affinity'],prior,prior)-np.sum(prior**2)
        return int(np.lexsort((-ig,risk))[0])
    raise ValueError(policy)


def play(game,hidden,policy,uniforms,threshold=.99):
    P=game['probabilities'];posterior=np.full(P.shape[1],1/P.shape[1])
    history=[];confident=None
    for step,u in enumerate(uniforms):
        e=experiment(game,policy,posterior,step)
        outcome=min(P.shape[-1]-1,int(np.searchsorted(np.cumsum(P[e,hidden]),u,side='right')))
        posterior*=P[e,:,outcome];posterior/=posterior.sum()
        guess=int(np.argmax(posterior));confidence=float(posterior[guess])
        history.append(dict(probe=e,outcome=outcome,guess=guess,confidence=confidence,entropy=float(_entropy(posterior))))
        if confident is None and confidence>=threshold:confident=(step+1,guess)
    return dict(final=int(np.argmax(posterior)),correct=int(np.argmax(posterior))==hidden,
                confident_step=None if confident is None else confident[0],
                confident_correct=None if confident is None else confident[1]==hidden,
                final_entropy=float(_entropy(posterior)),history=history)


def solve_probe_game(game):
    """Solve the finite zero-sum mixed game (probe vs hypothesis pair).

    Payoff is squared Hellinger separation 1-Bhattacharyya affinity.
    A dual pair distribution independently certifies the numerical
    saddle value to tolerance. This max-min separation objective is
    not a general optimal adaptive identification theorem.
    """
    from scipy.optimize import linprog
    E,H,_=game['probabilities'].shape
    i,j=np.triu_indices(H,1);A=1-game['affinity'][:,i,j]
    cost=np.zeros(E+1);cost[-1]=-1
    ub=np.concatenate((-A.T,np.ones((A.shape[1],1))),1)
    eq=np.ones((1,E+1));eq[0,-1]=0
    z=linprog(cost,A_ub=ub,b_ub=np.zeros(A.shape[1]),A_eq=eq,b_eq=[1.],
              bounds=[(0,None)]*E+[(None,None)],method='highs')
    if not z.success:raise ArithmeticError("finite mixed game solve failed")
    w=np.maximum(z.x[:-1],0);w/=w.sum()
    q=np.maximum(-z.ineqlin.marginals,0);q/=q.sum()
    lower=float(np.min(A.T@w));upper=float(np.max(A@q))
    if upper-lower>1e-8 or lower>upper+1e-10:raise ArithmeticError("mixed-game saddle replay failed")
    return dict(strategy=w,dual=q,lower=lower,upper=upper,pure_value=float(np.max(np.min(A,axis=1))))


def play_mixed(game,hidden,policy,uniforms,policy_uniforms,threshold=.99):
    P=game['probabilities'];posterior=np.full(P.shape[1],1/P.shape[1]);history=[];confident=None
    strategy=game['mixed']['strategy']
    for step,u in enumerate(uniforms):
        if policy=='mixed-game' or (policy=='hybrid-game' and step%4==0):
            e=min(len(P)-1,int(np.searchsorted(np.cumsum(strategy),policy_uniforms[step],side='right')))
        else:e=experiment(game,'information' if policy=='hybrid-game' else policy,posterior,step)
        outcome=min(P.shape[-1]-1,int(np.searchsorted(np.cumsum(P[e,hidden]),u,side='right')))
        posterior*=P[e,:,outcome];posterior/=posterior.sum()
        guess=int(np.argmax(posterior));confidence=float(posterior[guess])
        history.append(dict(probe=e,outcome=outcome,guess=guess,confidence=confidence,entropy=float(_entropy(posterior))))
        if confident is None and confidence>=threshold:confident=(step+1,guess)
    return dict(final=int(np.argmax(posterior)),correct=int(np.argmax(posterior))==hidden,
        confident_step=None if confident is None else confident[0],confident_correct=None if confident is None else confident[1]==hidden,
        final_entropy=float(_entropy(posterior)),history=history)
