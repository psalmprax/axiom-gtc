"""Opt-in R30 intrinsic phase grammar synthesis, retained R29 portfolio."""
from .full_unitary_r29 import full_unitary_r29_candidates
from .intrinsic_phase_rank import intrinsic_phase_synthesis,intrinsic_hybrid_synthesis
from .intrinsic_symplectic_r30 import intrinsic_affine_candidates,intrinsic_symplectic_candidates
from .continuous_heisenberg import compile_continuous
from .affine_phase_network import _eligible
from .reconciled_full_unitary import _proxy


def full_unitary_r30_candidates(n,program,*,include_r29=True,include_intrinsic_symplectic=False,state_cap=1<<22,refine_routes=()):
    """Return exact projective routes. Rank proof is scoped to the phase
    grammar, with arbitrary-angle residual retained explicitly. For wide pure
    affine-phase blocks use intrinsic synthesis directly rather than running
    the old entire portfolio. Original route always retained.
    """
    p=tuple(tuple(r) for r in program)
    if type(n) is not int or not 1<=n<=256 or len(p)>4096:raise ValueError('scope')
    compile_continuous(n,p,fold=False)
    if include_intrinsic_symplectic and n>64:raise ValueError('intrinsic symplectic width')
    out=full_unitary_r29_candidates(n,p) if include_r29 and n<=24 else {'original':{'program':p}}
    sources={'original':p}
    for mode in ('cx','depth'):
        k=min(out,key=lambda k:_proxy(out[k]['program'],mode));sources[k]=out[k]['program']
    if isinstance(refine_routes,str) or len(refine_routes)>8 or any(k not in out for k in refine_routes):raise ValueError('refinement routes')
    sources.update({k:out[k]['program'] for k in refine_routes});seen=set()
    for name,q in sources.items():
        if q in seen:continue
        seen.add(q);paths={}
        if all(_eligible(row) for row in q):
            try:r=intrinsic_hybrid_synthesis(n,q,state_cap=state_cap)
            except ValueError as e:r={'admitted':False,'reason':str(e)}
            if r['admitted']:paths.update({f'intrinsic_{k}':{'program':v,'certificate':{a:b for a,b in r.items() if a!='options'}} for k,v in r['options'].items()})
        else:paths.update(intrinsic_affine_candidates(n,q,state_cap=state_cap))
        if include_intrinsic_symplectic:paths.update(intrinsic_symplectic_candidates(n,q,state_cap=state_cap))
        out.update({name+'__'+k:v for k,v in paths.items()})
    return out
