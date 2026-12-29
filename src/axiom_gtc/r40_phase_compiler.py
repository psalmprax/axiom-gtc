"""Experimental R40 phase routing with explicit R39 resource limits."""
from .r40_dynamic_phase import synthesize_dynamic_phase
from .r40_commute_phase import optimize_commutation
from .r40_flat_span import optimize_flat_span
from .r39_phase_chart import synthesize_phase_chart,_continuous_cost
from .r38_phase_portfolio import _cost
from .verified_tensor_pair_elimination import restore_phase
from .intrinsic_phase_rank import stream_phase_signature,fast_phase_certificate,_coefficients

def compile_phase(n,program,*,baseline=None,seed_chart=(),continuous=False,enable_span=False,phase_cap=None,cx_cap=None,depth_cap=None):
    if continuous and enable_span:raise ValueError('span requires exact pi/4 phase grammar')
    program=tuple(program);sig=stream_phase_signature(n,program);proof=sig if continuous else fast_phase_certificate(sig)
    costfn=_continuous_cost if continuous else _cost
    d=synthesize_dynamic_phase(n,program,baseline=baseline,seed_chart=seed_chart,continuous=continuous)
    options={f'dynamic-{k}':v for k,v in d['options'].items()};base=options['dynamic-r39']['cost']
    def add_schedule(name,c):
        r=optimize_commutation(n,c,continuous=continuous,bidirectional=True)
        for k,v in r['options'].items():options[f'{name}-{k}']=v
    add_schedule('r39-schedule',d['options']['r39']['circuit'])
    if d['selected']!='r39':add_schedule('dynamic-schedule',d['circuit'])
    refusals={}
    if enable_span:
        masks=tuple(z for z,k in _coefficients(sig.phases).items() if k&1)
        if len(masks)>160:refusals['span']='bounded flat census'
        else:
            r=optimize_flat_span(n,masks)
            if r['t']<len(masks):
                law=restore_phase(n,program,r['masks']);chart=synthesize_phase_chart(n,law)
                k=min(chart['options'],key=lambda x:chart['options'][x]['cost'])
                opt=chart['options'][k]['circuit'];options['span-chart']=chart['options'][k];add_schedule('span-schedule',opt)
    for k,o in options.items():
        s=stream_phase_signature(n,o['circuit'])
        if (s if continuous else fast_phase_certificate(s))!=proof:raise ArithmeticError('full phase equivalence')
        if costfn(n,o['circuit'])!=tuple(o['cost']):raise ArithmeticError('resource certificate')
    caps=(phase_cap,cx_cap,depth_cap)
    if any(v is not None and (type(v) is not int or v<0) for v in caps):raise ValueError('resource caps')
    caps=tuple(b if c is None else c for b,c in zip(base,caps))
    feasible=[k for k,o in options.items() if all(a<=b for a,b in zip(o['cost'],caps))]
    selected=min(feasible,key=lambda k:options[k]['cost']) if feasible else None
    return dict(admitted=selected is not None,selected_route=selected,
        options=options,circuit=options[selected]['circuit'] if selected else None,cost=options[selected]['cost'] if selected else None,
        caps=caps,refusals=refusals,scope='exact diagonal phase law, logical resource caps; continuous phase count is rotations, not T' if continuous else 'exact pi/4 diagonal phase law, logical T/CNOT/depth caps')
