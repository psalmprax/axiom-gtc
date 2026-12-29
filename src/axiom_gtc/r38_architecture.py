"""Experimental, typed R38 architecture. No implicit semantic substitutions.

Proof and uncertainty are distinguished: an exact finite phase law, bounded
observable estimate, physical memory-circuit export, learned distribution
and finite-domain program equivalence are different result types. The
existing R37 interface remains unchanged; selecting R38 is explicit.
"""
from itertools import product
import numpy as np


def compile_task(kind,*,payload):
    if not isinstance(payload,dict):raise ValueError('typed payload')
    p=dict(payload)
    if kind=='phase-law':
        from .r38_phase_portfolio import compile_phase_law
        return compile_phase_law(**p)
    if kind=='pauli-flow':
        from .r38_pauli_flow_refined import observables_flow
        return observables_flow(**p)
    if kind=='steady-memory':
        from .r38_steady_memory import reduce_redundant_checks,export_steady_memory
        schedule=p.pop('schedule');keep=p.pop('keep_per_axis',None)
        certificate=None
        if keep is not None:schedule,certificate=reduce_redundant_checks(schedule,keep)
        memory,resource=export_steady_memory(schedule,**p)
        return dict(admitted=True,selected_route='steady_physical_memory_export',memory=memory,
                    resource=resource,check_certificate=certificate,
                    scope='bounded modeled memory circuit, not a physical-device claim')
    if kind=='stem-marginals':
        from .r38_dependency_geometry import cached_shared_candidate_marginals,OPS
        candidates=tuple(p.pop('candidates'));xs=np.asarray(p.pop('xs'));k=np.asarray(p.pop('kernel'),dtype=float)
        cap=p.pop('cap',32768)
        if p or not 1<=len(candidates)<=4096 or xs.ndim!=2 or not 1<=len(xs)<=64 or not 1<=xs.shape[1]<=4 or not np.issubdtype(xs.dtype,np.integer) or (xs<0).any() or (xs>=8).any() or not 64<=cap<=32768:
            raise ValueError('bounded STEM query')
        if k.shape!=(len(OPS),8,8,8) or not np.isfinite(k).all() or (k<0).any() or not np.allclose(k.sum(-1),1.,rtol=0,atol=1e-10):raise ValueError('stochastic kernel')
        try:r=np.array(list(cached_shared_candidate_marginals(candidates,xs,k,cap)))
        except OverflowError:return dict(admitted=False,reason='factor cap',scope='learned distribution')
        return dict(admitted=True,selected_route='cached_shared_operand_geometry',probabilities=r,
                    scope='learned stochastic marginals; not mathematical proofs')
    if kind=='stem-verify':
        from .r38_dependency_geometry import verify_values,ripple_word
        original=p.pop('original');candidate=p.pop('candidate');n=p.pop('variables')
        if p or type(n) is not int or not 1<=n<=4:raise ValueError('finite 3-bit word proof scope')
        xs=np.array(list(product(range(8),repeat=n)),dtype=np.int64)
        a=verify_values(original,xs);b=verify_values(candidate,xs)
        if not np.array_equal(a,ripple_word(original,xs)) or not np.array_equal(b,ripple_word(candidate,xs)):
            raise ArithmeticError('independent evaluators disagree')
        bad=np.flatnonzero(a!=b)
        witness=None if len(bad)==0 else dict(inputs=xs[bad[0]].tolist(),original=int(a[bad[0]]),candidate=int(b[bad[0]]))
        return dict(admitted=not len(bad),selected_route='dual_finite_domain_verifier',domain_size=len(xs),witness=witness)
    from .r37_unified_compiler import compile_task as prior
    return prior(kind,payload=p)
