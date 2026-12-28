"""Opt-in R28 complete-unitary portfolio. Existing R26 APIs are unchanged."""
from .continuous_heisenberg import compile_continuous
from .affine_phase_network import affine_phase_candidates
from .commutation_frontier import frontier_candidates
from .parallel_affine_stars import parallel_stars
from .commuting_geometry import commuting_geometry_candidates
from .full_unitary_portfolio import full_unitary_candidates
from .rolling_pauli_frame import rolling_full_unitary_candidates
from .reconciled_full_unitary import reconciled_full_unitary_candidates,_proxy


def full_unitary_r28_candidates(n,primitive,*,include_r26=True,include_geometry=False,include_wide_r26=False,refine_routes=(),window=96,exact_cap=12_000):
    """Return exact projective circuit candidates, not a universal optimum.

    Original and previous portfolio options remain present. Resource proxies
    only screen candidates; caller may measure all routes in a target basis.
    Multi-axis geometry is experimental and opt-in. For >24 wires use
    structured frontier/affine/star routes by default. Explicit wide R26
    search is capped at 64 wires and 8/16/32 gate windows. The caller can
    supply names of measured incumbent routes to refine (not arbitrary
    unverified programs).
    """
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    if any(type(v) is not bool for v in (include_r26,include_geometry,include_wide_r26)):raise ValueError('flags')
    if include_wide_r26 and (n>64 or not include_r26):raise ValueError('wide incumbent bound')
    p=tuple(tuple(r) for r in primitive)
    if len(p)>4096:raise ValueError('program cap')
    compile_continuous(n,p,fold=False)
    if include_geometry and n>24:raise ValueError('multi-axis geometry width cap')
    out={'original':{'program':p}}
    if include_r26 and n<=24:
        out.update(full_unitary_candidates(n,p));out.update(rolling_full_unitary_candidates(n,p));out.update(reconciled_full_unitary_candidates(n,p))
    elif include_wide_r26:
        out.update(full_unitary_candidates(n,p,windows=(8,16,32)));out.update(rolling_full_unitary_candidates(n,p,windows=(8,16,32)));out.update(reconciled_full_unitary_candidates(n,p,windows=(8,16,32)))
    sources={'original':p}
    for mode in ('cx','depth'):
        k=min(out,key=lambda k:_proxy(out[k]['program'],mode));sources[k]=out[k]['program']
    if isinstance(refine_routes,str) or len(refine_routes)>8 or any(k not in out for k in refine_routes):raise ValueError('refinement routes')
    for k in refine_routes:sources[k]=out[k]['program']
    seen=set()
    for name,q in sources.items():
        if q in seen:continue
        seen.add(q);paths=frontier_candidates(n,q,window=window,exact_cap=0)
        paths.update(affine_phase_candidates(n,q,exact_cap=exact_cap));paths['parallel_original']=parallel_stars(n,q)
        out.update({name+'__'+k:v for k,v in paths.items()})
    if include_geometry:out.update(commuting_geometry_candidates(n,p))
    return out
