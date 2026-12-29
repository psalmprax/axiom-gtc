"""Experimental R39 typed architecture, preserving all R38 semantics."""
def compile_task(kind,*,payload):
    if not isinstance(payload,dict):raise ValueError('typed payload')
    p=dict(payload)
    if kind=='joint-phase':
        from .r39_phase_compiler import compile_joint_phase
        return compile_joint_phase(**p)
    if kind=='continuous-chart':
        from .r39_phase_compiler import compile_continuous_chart
        return compile_continuous_chart(**p)
    if kind=='shared-observables':
        from .r39_shared_portfolio import observables_shared_portfolio
        return observables_shared_portfolio(**p)
    if kind=='correlated-memory':
        from .r38_steady_memory import reduce_redundant_checks
        from .r39_physical_memory import export_r39_memory
        schedule=p.pop('schedule');keep=p.pop('keep_per_axis',None);certificate=None
        if keep is not None:schedule,certificate=reduce_redundant_checks(schedule,keep)
        memory,resource=export_r39_memory(schedule,**p)
        return dict(admitted=True,selected_route='r39_physical_memory_export',memory=memory,
            resource=resource,check_certificate=certificate,scope='explicit modeled noise; not actual hardware')
    if kind=='conditional-recovery':
        from .r39_joint_recovery import ConditionalRecovery
        dem=p.pop('joint_dem');columns=p.pop('split_columns');syndrome=tuple(p.pop('syndrome'));fallback=p.pop('fallback');iterations=p.pop('iterations',3)
        if p or any(x not in (0,1) for x in syndrome) or type(fallback) is not int or not 0<=fallback<1<<dem.num_observables:
            raise ValueError('conditional decoder contract')
        decoder=ConditionalRecovery(dem,columns,iterations);prediction,valid=decoder.decode(syndrome,fallback)
        return dict(admitted=valid,prediction=prediction,scope='approximate conditioning and exact target syndrome completion; not proof of logical correctness')
    if kind=='polynomial-verify':
        from .r39_proof_search import polynomial_verify
        try:ok,witness,certificate=polynomial_verify(**p)
        except OverflowError:return dict(admitted=False,reason='exact proof grid cap',scope='integer polynomial')
        return dict(admitted=ok,witness=witness,certificate=certificate,scope='exact integer polynomial equivalence')
    if kind=='monotone-proof-search':
        from .r39_proof_search import monotone_proof_search
        return dict(**monotone_proof_search(**p),scope='finite candidate pool; guarantees require exact verification and witness callbacks')
    from .r38_architecture import compile_task as prior
    return prior(kind,payload=p)
