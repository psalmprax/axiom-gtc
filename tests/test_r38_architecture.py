import numpy as np
from axiom_gtc.r38_architecture import compile_task
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.r38_dependency_geometry import expr,var,OPS

def test_typed_phase_and_observable():
    r=compile_task('phase-law',payload={'n':4,'program':tuple(('R',0,m,A.pi(1,4)) for m in range(1,16))})
    assert r['admitted'] and r['options'][r['selected_route']]['cost'][0]==0
    q=compile_task('pauli-flow',payload={'n':3,'gates':(('H',0),('CX',0,1)),'observables':((0,3),(3,0),(0,1))})
    assert q['admitted'] and np.allclose([x['estimate'] for x in q['results']],[1,1,0])

def test_model_never_substitutes_for_proof():
    x,y=var(0),var(1);original=expr('s',expr('p',x,y),y)
    k=np.full((len(OPS),8,8,8),1/8)
    r=compile_task('stem-marginals',payload={'candidates':[x,y],'xs':[[1,2],[4,7]],'kernel':k})
    assert r['admitted'] and r['probabilities'].shape==(2,2,8)
    v=compile_task('stem-verify',payload={'original':original,'candidate':x,'variables':2})
    assert v['admitted'] and v['domain_size']==64
    v=compile_task('stem-verify',payload={'original':original,'candidate':y,'variables':2})
    assert not v['admitted'] and v['witness'] is not None

def test_steady_export_opt_in():
    import pytest
    pytest.importorskip('stim')
    from axiom_gtc.external_bicycle_qec import translation_parallel_extraction,R18_CROSS2_ORDER
    s=translation_parallel_extraction('shear8',ancillas=64,redundant=True,direction_order=R18_CROSS2_ORDER)[0]
    r=compile_task('steady-memory',payload=dict(schedule=s,axis='X',rounds=3,keep_per_axis=30,
          profile=dict(cnot=.002,prep=.002,readout=.002,idle=.002,correlated_idle=0.)))
    assert r['admitted'] and r['resource']['total_wires']==124 and r['resource']['cnot']==1440
