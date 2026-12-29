"""Bounded proof-guided phase synthesis with exact resource admission."""
from .intrinsic_phase_rank import stream_phase_signature,_coefficients,fast_phase_certificate
from .verified_tensor_pair_elimination import restore_phase,pair_eliminate
from .r38_affine_flat import optimize_flats
from .r39_joint_flat import optimize_joint_flats
from .r39_phase_chart import synthesize_phase_chart,synthesize_continuous_chart

def _admit(options,caps):
    eligible=[k for k,v in options.items() if all(a is None or b<=a for a,b in zip(caps,v['cost']))]
    selected=min(eligible,key=lambda k:options[k]['cost']) if eligible else None
    return dict(admitted=selected is not None,selected_route=selected,
                circuit=options[selected]['circuit'] if selected else None,options=options,
                cost=options[selected]['cost'] if selected else None,limits=caps)

def _caps(values,baseline):
    for v in values:
        if v is not None and (type(v) is not int or v<0):raise ValueError('resource caps')
    return tuple(b if v is None else v for b,v in zip(baseline,values))

def compile_joint_phase(n,program,*,t_cap=None,cx_cap=None,depth_cap=None,chart_steps=64):
    """Default: no increase in any logical resource relative to input R38 walk."""
    program=tuple(program);sig=stream_phase_signature(n,program)
    if sig.shift or sig.rows!=tuple(1<<i for i in range(n)):raise ValueError('diagonal law only')
    coeff=_coefficients(sig.phases);m=tuple(z for z,k in coeff.items() if k&1)
    if len(m)>256:raise ValueError('bounded odd parity count')
    proof=fast_phase_certificate(sig);base=synthesize_phase_chart(n,program,chart_steps=chart_steps)
    options={f'baseline-{k}':v for k,v in base['options'].items()};limits=_caps((t_cap,cx_cap,depth_cap),base['options']['r38_walk']['cost'])
    candidates={'pair':pair_eliminate(n,m,max_pairs=1500,max_rounds=12,witness_cap=8,lookahead=2)['masks']}
    refusals={}
    if len(m)<=160:
        candidates['flat']=optimize_flats(n,m)['masks']
        candidates['joint']=optimize_joint_flats(n,m)['masks']
    else:refusals['flat']=refusals['joint']='bounded flat census'
    seen={tuple(sorted(m))}
    for name,masks in candidates.items():
        masks=tuple(sorted(masks))
        if masks in seen:continue
        seen.add(masks);law=restore_phase(n,program,masks)
        try:r=synthesize_phase_chart(n,law,chart_steps=chart_steps)
        except ValueError as e:refusals[name]=str(e);continue
        for route,v in r['options'].items():
            if fast_phase_certificate(stream_phase_signature(n,v['circuit']))!=proof:raise ArithmeticError('full phase equivalence')
            options[f'{name}-{route}']=v
    return dict(**_admit(options,limits),refusals=refusals,scope='logical Clifford+T phase-law synthesis')

def compile_continuous_chart(n,program,*,rotation_cap=None,cx_cap=None,depth_cap=None,chart_steps=64):
    r=synthesize_continuous_chart(n,program,chart_steps=chart_steps);o=r['options']
    limits=_caps((rotation_cap,cx_cap,depth_cap),o['r38_walk']['cost'])
    return dict(**_admit(o,limits),scope='exact continuous diagonal phase-law synthesis; no inferred T count')
