import numpy as np
from axiom_gtc.r40_architecture import compile_task
from axiom_gtc.continuous_heisenberg import PhaseAngle as A

def test_phase_stream_and_exact_rational():
    p=tuple(('R',0,i,A.pi(1,4)) for i in (1,3,7,9,15))
    r=compile_task('r40-phase',payload=dict(n=4,program=p))
    assert r['admitted'] and all(a<=b for a,b in zip(r['cost'],r['caps']))
    r=compile_task('streamed-observables',payload=dict(n=3,gates=(('H',0),('CX',0,1)),observables=((0,3),(3,0),(0,1)),max_table_entries=256,max_live_entries=2048))
    assert r['admitted'] and r['peak_live_entries']<=2048 and np.allclose([x['estimate'] for x in r['results']],[1,1,0])
    x=('x',);p=('p',x,('c',1));product=('m',x,p)
    # Use identity proof, followed by domain alias x/x != 1 at x=0.
    r=compile_task('rational-verify',payload=dict(e=('d',x,x),c=('c',1)))
    assert not r['admitted'] and r['witness'] is not None

def test_recovery_explicit():
    import pytest
    stim=pytest.importorskip('stim');pytest.importorskip('ldpc');pytest.importorskip('tesseract_decoder')
    j=stim.DetectorErrorModel('error(0.1) D0 D1 L0\nerror(0.2) D0\nerror(0.2) D1')
    s=stim.DetectorErrorModel('error(0.1) D0 L0\nerror(0.2) D0')
    r=compile_task('fault-path-recovery',payload=dict(joint_dem=j,split_dem=s,split_columns=(0,),syndrome=(1,1)))
    assert r['selected_route']=='r40-conditional-path' and r['predictions'][r['selected_route']] in (0,1)
