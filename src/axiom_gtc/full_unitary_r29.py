"""R29 opt-in exact compilation and hardware-coupling candidate interfaces."""
from .full_unitary_r28 import full_unitary_r28_candidates
from .clifford_phase_closure import closure_candidates
from .modular_phase_geometry import modular_phase_candidates,factorized_exact_t
from .modular_symplectic import modular_symplectic_candidates
from .topological_affine import topological_candidates,Coupling
from .dynamic_topology_routing import dynamic_routing_candidates
from .continuous_heisenberg import compile_continuous
from .affine_phase_network import _eligible
from .reconciled_full_unitary import _proxy


def full_unitary_r29_candidates(n,program,*,include_r28=True,include_modular_geometry=False,refine_routes=()):
    """Return exact projective R29 portfolio without discarding R28.
    Multi-axis modular geometry is opt-in and capped at 24 wires. Pure affine
    phase factors are independently optimized up to 256 total wires.
    """
    p=tuple(tuple(r) for r in program)
    if type(n) is not int or not 1<=n<=256 or len(p)>4096:raise ValueError('scope')
    compile_continuous(n,p,fold=False)
    out=full_unitary_r28_candidates(n,p) if include_r28 else {'original':{'program':p}}
    sources={'original':p}
    for mode in ('cx','depth'):
        k=min(out,key=lambda k:_proxy(out[k]['program'],mode));sources[k]=out[k]['program']
    if isinstance(refine_routes,str) or len(refine_routes)>8 or any(k not in out for k in refine_routes):raise ValueError('refinement routes')
    sources.update({k:out[k]['program'] for k in refine_routes});seen=set()
    for name,q in sources.items():
        if q in seen:continue
        seen.add(q);paths={}
        if n<=64:paths.update(closure_candidates(n,q));paths.update(modular_phase_candidates(n,q))
        if include_modular_geometry:paths.update(modular_symplectic_candidates(n,q))
        if all(_eligible(r) for r in q):paths['factor_exact_t']=factorized_exact_t(n,q)
        out.update({name+'__'+k:v for k,v in paths.items()})
    return out


def topology_r29_candidates(n,program,edges,*,weights=None,beam_width=8):
    """Fixed-output and dynamic native routes, explicit logical final map.
    Do not silently use mapped routes as fixed-wire subroutines.
    """
    edges=tuple(edges);program=tuple(tuple(r) for r in program);graph=Coupling(n,edges,weights)
    fixed=topological_candidates(n,program,edges,weights=weights)
    out={k:{**v,'final_layout':tuple(range(n))} for k,v in fixed.items()}
    out.update(dynamic_routing_candidates(n,program,edges,weights=weights,beam_width=beam_width))
    return out
