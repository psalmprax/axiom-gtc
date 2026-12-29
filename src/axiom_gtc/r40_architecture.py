"""Explicit opt-in R40 routes; R39 and earlier kinds remain unchanged."""
def compile_task(kind,*,payload):
    if not isinstance(payload,dict):raise ValueError('typed payload')
    p=dict(payload)
    if kind=='r40-phase':
        from .r40_phase_compiler import compile_phase
        return compile_phase(**p)
    if kind=='streamed-observables':
        from .r40_stream_flow import observables_streamed_flow
        return observables_streamed_flow(**p)
    if kind=='rational-verify':
        from .r40_rational_proof import rational_verify
        ok,witness,certificate=rational_verify(**p)
        return dict(admitted=ok,witness=witness,certificate=certificate,scope='exact univariate rational expressions and derivative calculus with original domains')
    if kind=='typed-proof-search':
        from .r40_rational_proof import typed_search
        return dict(**typed_search(**p),scope='finite candidate pool; guarantees require exact verification and witness callbacks')
    if kind=='fault-path-recovery':
        from .r40_fault_recovery import FaultAwareRecovery
        joint=p.pop('joint_dem');split=p.pop('split_dem');cols=p.pop('split_columns');sy=tuple(p.pop('syndrome'))
        if p or any(x not in (0,1) for x in sy):raise ValueError('binary syndrome contract')
        r,cert=FaultAwareRecovery(joint,split,cols).decode_all(sy)
        return dict(predictions=r,certificate=cert,selected_route='r40-conditional-path',
                    scope='approximate conditional recovery with exact syndrome path checks, not proof of logical correctness')
    from .r39_architecture import compile_task as prior
    return prior(kind,payload=p)
