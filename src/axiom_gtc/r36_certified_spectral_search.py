"""Combine exact Fourier quotient and coherent amplification for bounded search.

Proof-guided exhaustive quotient is a classical algorithm. Coherent amplification
is tested on that quotient, including mark construction, not a quantum advantage.
"""
import hashlib,itertools,math
from dataclasses import dataclass,asdict
import numpy as np
from .r36_spectral_quotient import SpectralQuotient
from .amplitude_amplify_r36 import orbit_amplify,dense_amplify

def _real_twice(m,poly):
    if m==2:return 2*poly[:,0]
    if m==3:return 2*poly[:,0]-poly[:,1]
    if m==4:return 2*poly[:,0]
    if m==6:return 2*poly[:,0]+poly[:,1]
    raise ValueError("exact real objective order must be 2,3,4,6")

def _packed_grid(f,limit):
    if f.quotient_count>limit:raise MemoryError("exact quotient enumeration cap")
    return np.array(list(itertools.product(*(range(int(d)) for d in f.packed_radices))),dtype=np.int64).reshape(int(f.quotient_count),f.packed_coordinates)

def lift(f,labels):
    u=f.unpack(labels);start=0;out=np.zeros((len(labels),f.n),np.int64)
    for w,e,r in zip(f.chart.factors,f.chart.crt.idempotents,f.radices):
        k=len(r);y=np.zeros((len(labels),f.n),np.int64);y[:,:k]=u[:,start:start+k];start+=k
        out+=e*(y@w.right.T%w.modulus)
    return out%f.m

@dataclass(frozen=True)
class SearchCertificate:
    optimum_twice:int
    optimum_classes:int
    class_count:int
    period_count:int
    witness:tuple
    score_sha256:str

def solve(f,limit=65536):
    if f.m not in (2,3,4,6):raise ValueError("unsupported exact real objective")
    labels=_packed_grid(f,limit);x=lift(f,labels)
    if not np.array_equal(f.packed_labels(x),labels):raise ArithmeticError("quotient lift")
    p,_=f.evaluate_packed(x);scores=_real_twice(f.m,p)
    best=int(np.max(scores));i=int(np.argmax(scores))
    c=SearchCertificate(best,int(np.count_nonzero(scores==best)),len(scores),f.period_count,
                        tuple(int(v) for v in x[i]),hashlib.sha256(scores.astype('<i8').tobytes()).hexdigest())
    # Proof check separate from fast route; certifies optimum on all quotient classes.
    if not verify(f,c,limit):raise ArithmeticError("search certificate rejected")
    return c,scores

def verify(f,c,limit=65536):
    try:
        if len(c.witness)!=f.n or any(type(v) is not int or not 0<=v<f.m for v in c.witness):return False
        labels=_packed_grid(f,limit);x=lift(f,labels)
        if not np.array_equal(f.packed_labels(x),labels):return False
        p,_=f.evaluate_direct(x);scores=_real_twice(f.m,p)
        w,_=f.evaluate_direct(np.array(c.witness,dtype=np.int64)[None,:])
        return (int(np.max(scores))==c.optimum_twice==int(_real_twice(f.m,w)[0]) and
                np.count_nonzero(scores==c.optimum_twice)==c.optimum_classes and
                len(scores)==c.class_count and f.period_count==c.period_count and
                hashlib.sha256(scores.astype('<i8').tobytes()).hexdigest()==c.score_sha256)
    except (ValueError,TypeError,MemoryError,AttributeError):return False

def coherent_check(scores,iterations=None):
    marked=scores==np.max(scores);p=float(np.mean(marked))
    theta=math.asin(math.sqrt(p))
    k=max(0,round(math.pi/(4*theta)-.5)) if iterations is None else iterations
    initial=np.full(len(scores),1/math.sqrt(len(scores)),complex)
    state=orbit_amplify(initial,marked,k);dense=dense_amplify(initial,marked,k)
    err=float(np.max(abs(state-dense)))
    if err>1e-10:raise ArithmeticError("coherent quotient verification")
    return dict(iterations=k,initial_success=p,amplified_success=float(np.sum(abs(state[marked])**2)),max_complex_error=err)
