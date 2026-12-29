"""One typed interface for proof-supported quantum research operations.

Algorithms have distinct semantics; no generic substitution is made solely
because another representation has fewer qubits. Unsupported tasks refuse.
"""
from functools import lru_cache
import numpy as np
from .continuous_heisenberg import compile_continuous
from .r37_bidirectional import unified_expectations
from .r37_qubitized_qsp import filtered_sector,sector_engine
from .r36_hidden_fourier import HiddenFourierChart
from .r36_spectral_quotient import SpectralQuotient
from .r36_certified_spectral_search import solve,coherent_check
from .r36_dqi import columns,field_decode,verify_decoder,coherent_dqi
from .amplitude_amplify_r36 import orbit_amplify
from .r36_walk import BlockOracle,OrbitWalk

@lru_cache(maxsize=4)
def _bch_certificate(r):
    return verify_decoder(r)

def compile_task(kind,*,payload):
    """Run a bounded typed program; return the admitted representation/evidence.

    This is not a universal circuit synthesis API. Input domain, requested
    semantic result and proof obligations are explicit.
    """
    if not isinstance(payload,dict):raise ValueError("typed payload")
    p=dict(payload)
    if kind=="observables":
        n=p.pop("n");gates=p.pop("gates");obs=tuple(p.pop("observables"))
        return unified_expectations(compile_continuous(n,gates),obs,**p)
    if kind=="qubitized-filter":
        y,r=filtered_sector(**p);return dict(admitted=True,selected_route="coherent_lcu_qsp",state=y,certificate=r)
    if kind in ("hamiltonian","phase-estimation"):
        n=p.pop("n");terms=p.pop("terms");initial=p.pop("initial",0);v=np.asarray(p.pop("vector"),complex)
        rank_cap=p.pop("rank_cap",10);element_cap=p.pop("element_cap",1<<20);normalization=p.pop("normalization","sector")
        _,e,mapping,report=sector_engine(n,terms,initial,rank_cap=rank_cap,element_cap=element_cap,normalization=normalization)
        if v.shape!=(len(mapping),):raise ValueError("original sector vector")
        if kind=="hamiltonian":
            y,stats=e.chebyshev(v[mapping],**p);out=np.empty_like(y);out[mapping]=y
            return dict(admitted=True,selected_route="sector_chebyshev",state=out,certificate=report,analytical_tail=stats)
        phase=p.pop("phase_qubits")
        if p:raise ValueError("unknown phase-estimation arguments")
        j=e.qpe(v[mapping],phase)
        return dict(admitted=True,selected_route="sector_coherent_qpe",probabilities=np.sum(abs(j)**2,axis=(1,2)),
                    energy_grid=e.energy_grid(phase),certificate=report,resources=e.resource(phase))
    if kind=="coset-fourier":
        query=p.pop("frequencies");f=HiddenFourierChart(**p)
        return dict(admitted=True,selected_route="prime_power_annihilator",polynomials=[f.phase_polynomial(k) for k in query],
                    amplitudes=[f.amplitude(k) for k in query],support=f.support_size,subgroup=f.subgroup_size)
    if kind=="spectral-search":
        limit=p.pop("limit",65536);f=SpectralQuotient(**p);c,s=solve(f,limit)
        return dict(admitted=True,selected_route="exact_spectral_quotient",certificate=c,coherent_check=coherent_check(s))
    if kind=="amplification":
        v=np.asarray(p.pop("initial"),complex);mark=np.asarray(p.pop("marked"));k=p.pop("iterations")
        if p or len(v)>1<<20 or not 0<=k<=10000:raise ValueError("amplification cap or unknown argument")
        y=orbit_amplify(v,mark,k);return dict(admitted=True,selected_route="coherent_two_orbit",state=y,marked_probability=float(np.sum(abs(y[mark])**2)))
    if kind=="walk":
        k=p.pop("steps");oracle=BlockOracle(**p)
        if type(k) is not int or not 0<=k<=10000:raise ValueError("walk step cap")
        w=OrbitWalk(oracle);v=w.initial()
        for _ in range(k):v=w.step(v)
        return dict(admitted=True,selected_route="certified_block_orbit_walk",state=v,marked_probability=w.success(v),slots=w.dimension)
    if kind=="dqi":
        r=p.pop("r");rhs=p.pop("rhs")
        if p:raise ValueError("known BCH task only")
        cols=columns(r); cert=_bch_certificate(r)
        y,prob,collisions,_=coherent_dqi(cols,2*r,rhs,2,lambda s:field_decode(s,r))
        if collisions:raise ArithmeticError("BCH certificate collision")
        return dict(admitted=True,selected_route="certified_two_error_bch_dqi",amplitudes=y,postselection=prob,decoder_certificate=cert)
    raise ValueError("unsupported operation: no proved equivalence")
