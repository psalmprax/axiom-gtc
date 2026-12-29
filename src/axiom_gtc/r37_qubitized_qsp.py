"""Coherent QSP on Pauli-LCU qubitization without dense spectral square root.

For each H/alpha eigenplane, R SELECT is the real 2x2 rotation. The diagonal
change of basis diag(1,-i) gives the conventional complex QSP signal and fixes
the signal component. Opposite phase sequences coherently average scalar real
responses even for complex Hermitian H. This is a bounded classical simulator.
"""
from fractions import Fraction
import math
import numpy as np
from .qubitized_hamiltonian_r36 import (
    QubitizedHamiltonian,build_certificate,verify_certificate,_word
)
from .r36_qsvt import polynomial_from_phases,validate_polynomial

def _coalesce(cert):
    sums={}
    for w,x,z,s in cert.reduced:sums[x,z]=sums.get((x,z),Fraction(0))+s*Fraction(w)
    terms=[]
    for (x,z),f in sums.items():
        if not f:continue
        w=float(f)
        if not math.isfinite(w) or Fraction(w)!=f:raise ValueError("nonexact contracted coefficient")
        terms.append((w,x,z))
    return terms

def _signal_phase(e,state,phi):
    # exp(i phi (2 |G><G|-I))
    a=np.exp(1j*phi);b=np.exp(-1j*phi)
    return b*state+(a-b)*e.signal[:,None]*e.project(state)[None,:]

def _branch(e,v,phases):
    state=e.lift(v)
    for i in range(len(phases)-1,-1,-1):
        state=_signal_phase(e,state,phases[i])
        if i:state=e.walk(state)
    return state

def coherent_qsp(engine,vector,phases,coefficients):
    if not isinstance(engine,QubitizedHamiltonian):raise ValueError("certified LCU required")
    p=np.asarray(phases,float);c=np.asarray(coefficients,float)
    if p.ndim!=1 or c.shape!=p.shape or len(p)<2 or len(p)>64 or not np.isfinite(p).all():
        raise ValueError("finite matching phase sequence")
    validate_polynomial(c)
    diff=float(np.sum(abs(polynomial_from_phases(p)-c)))
    if diff>1e-8:raise ValueError("phase polynomial mismatch")
    v=engine.state(vector);norm=float(np.linalg.norm(v))
    plus=_branch(engine,v,p);minus=_branch(engine,v,-p)
    # branch H preparation and final H: branch0=(plus+minus)/2.
    branch0=(plus+minus)/2;branch1=(plus-minus)/2
    selected=engine.project(branch0)
    branch_norm=float(np.vdot(branch0,branch0).real+np.vdot(branch1,branch1).real)
    if abs(branch_norm-norm*norm)>1e-8*max(1,norm*norm):raise ArithmeticError("coherent norm")
    return selected,dict(phase_polynomial_l1_error=diff,degree=len(p)-1,
                         walk_calls=2*(len(p)-1),logical_query_depth_per_branch=len(p)-1,
                         coherence_branch_norm=branch_norm,selection_probability=float(np.vdot(selected,selected).real)/(norm*norm) if norm else 0.,
                         joint_complex_elements=2*engine.labels*engine.dim)

def sector_engine(n,terms,initial,*,rank_cap=10,element_cap=1<<20,normalization="sector"):
    if normalization not in ("sector","original"):raise ValueError("explicit normalization required")
    cert=build_certificate(n,terms,initial,rank_cap)
    if not verify_certificate(cert,n,cert.original,initial):raise ArithmeticError("sector certificate")
    rank=len(cert.basis);original_alpha=math.fsum(abs(t[0]) for t in cert.original)
    if not original_alpha:raise ValueError("zero normalization")
    if normalization=="sector" and rank:
        try:
            reduced=_coalesce(cert)
            e=QubitizedHamiltonian(rank,reduced,rank_cap=rank,element_cap=element_cap)
            if e.dim!=1<<rank:raise ValueError("contracted rank mismatch")
            mapping=np.fromiter((_word(k,e.cert.basis) for k in range(e.dim)),dtype=np.intp)
            if len(np.unique(mapping))!=len(mapping):raise ArithmeticError("coordinate permutation")
            return cert,e,mapping,dict(contracted=True,normalization="sector",original_alpha=original_alpha,alpha=e.alpha,
                    original_label_count=1<<((len(cert.reduced)-1).bit_length()),selected_label_count=e.labels)
        except ValueError:
            pass
    e=QubitizedHamiltonian(n,cert.original,initial,rank_cap=rank_cap,element_cap=element_cap)
    return cert,e,np.arange(e.dim),dict(contracted=False,normalization="original",original_alpha=original_alpha,alpha=e.alpha,
                    original_label_count=e.labels,selected_label_count=e.labels)

def filtered_sector(n,terms,initial,vector,phases,coefficients,*,rank_cap=10,element_cap=1<<20,normalization="sector"):
    cert,e,mapping,report=sector_engine(n,terms,initial,rank_cap=rank_cap,element_cap=element_cap,normalization=normalization)
    v=np.asarray(vector,complex)
    if v.shape!=(len(mapping),) or not np.isfinite(v).all():raise ValueError("original sector vector required")
    y,stats=coherent_qsp(e,v[mapping],phases,coefficients)
    out=np.empty_like(y);out[mapping]=y
    return out,dict(report,**stats,ambient_wires=n,sector_rank=len(cert.basis),sector_amplitudes=e.dim)
