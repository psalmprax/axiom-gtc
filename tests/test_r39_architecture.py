import numpy as np
from axiom_gtc.r39_architecture import compile_task
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from fractions import Fraction

def test_chart_and_polynomial():
    p=tuple(('R',0,m,A.pi(1,4)) for m in range(1,16))+ (('R',0,17,A.pi(1,4)),)
    r=compile_task('joint-phase',payload={'n':5,'program':p})
    assert r['admitted'] and all(a<=b for a,b in zip(r['cost'],r['limits']))
    r=compile_task('continuous-chart',payload={'n':5,'program':(('R',0,17,A(Fraction(1,7),Fraction(3,11))),)})
    assert r['admitted'] and r['cost'][0]==1
    x,y,z=('v',0),('v',1),('v',2);a=('p',('m',x,y),('m',x,z));b=('m',x,('p',y,z))
    r=compile_task('polynomial-verify',payload={'a':a,'b':b})
    assert r['admitted']
    r=compile_task('polynomial-verify',payload={'a':a,'b':('p',b,('m',('c',8),x))})
    assert not r['admitted'] and r['witness'] is not None

def test_shared_readouts_explicit_and_backward_api():
    g=(('H',0),('CX',0,1));q=((0,3),(3,0),(0,1))
    r=compile_task('shared-observables',payload=dict(n=3,gates=g,observables=q))
    assert r['admitted'] and np.allclose([x['estimate'] for x in r['results']],[1,1,0])
    r=compile_task('pauli-flow',payload=dict(n=3,gates=g,observables=q))
    assert r['admitted'] and np.allclose([x['estimate'] for x in r['results']],[1,1,0])

def test_qec_explicit_conditional_and_correlated_export():
    import pytest
    stim=pytest.importorskip('stim');pytest.importorskip('ldpc')
    dem=stim.DetectorErrorModel('error(0.1) D0 D1 L0\nerror(0.2) D0\nerror(0.2) D1')
    r=compile_task('conditional-recovery',payload=dict(joint_dem=dem,split_columns=(0,),syndrome=(1,1),fallback=0))
    assert r['admitted'] and r['prediction'] in (0,1)
    from axiom_gtc.external_bicycle_qec import translation_parallel_extraction,R18_CROSS2_ORDER
    s=translation_parallel_extraction('shear8',ancillas=64,redundant=True,direction_order=R18_CROSS2_ORDER)[0]
    r=compile_task('correlated-memory',payload=dict(schedule=s,axis='X',rounds=3,keep_per_axis=30,joint=True,profile=dict(cnot=.004,prep=.002,readout=.008,idle=.0015,correlated_idle=.0003)))
    assert r['admitted'] and r['resource']['total_wires']==124 and r['resource']['correlated_idle_pairs']>0
