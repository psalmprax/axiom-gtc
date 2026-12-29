import numpy as np
import pytest
from axiom_gtc.css_code_sector import rank
from axiom_gtc.r39_shortened_css import shorten,geometry_trial,select_rows,score_geometry,distance_screen
from axiom_gtc.r39_crossing_schedule import verify_coloring,low_logical_words,synthesize_coloring
from axiom_gtc.sparse_geometry_qec import css_from_rows

def test_exact_shortening_rank_and_refusals():
    x,z=shorten((15,),(15,),4,0,"Z",15)
    assert x==() and z==(7,)
    assert 4-2==3-rank(x)-rank(z)
    with pytest.raises(ValueError):shorten((15,),(15,),4,0,"Z",7)
    with pytest.raises(ValueError):shorten((3,),(5,),3,0,"Z",3)

def test_frozen_new_geometry():
    x,z,h,active=geometry_trial(390869)
    assert len(h)==8 and len(active)==64
    sx,xc=select_rows(x);sz,zc=select_rows(z)
    assert score_geometry(sx,sz,xc,zc)==(8,376,8,2236)
    assert css_from_rows(64,sx,sz).k==12
    assert all(r["lower"]==5 for r in distance_screen(sx,sz))

def test_crossing_parity_and_solver():
    bad={("X",0,0):0,("X",0,1):1,("Z",0,0):1,("Z",0,1):0}
    with pytest.raises(ValueError,match="parity"):verify_coloring((3,),(3,),bad,2)
    pytest.importorskip("ortools")
    slots,r=synthesize_coloring((3,),(3,),3,seed=1,limit=.1)
    assert slots is not None and verify_coloring((3,),(3,),slots,3)
    # Force reversal of the first relation in prior solution.
    before=slots["X",0,0]<slots["X",0,1]
    other,r=synthesize_coloring((3,),(3,),3,seed=1,limit=.1,cuts=[(("X",0,0,1,before),)])
    assert other is not None and (other["X",0,0]<other["X",0,1])!=before

def test_all_low_logical_words_tiny():
    # 4 data, one X and Z all-four stabilizer; all weight-two
    # nontrivial logical supports in both axes.
    out=low_logical_words((15,),(15,),4,half=1)
    assert len(out)==6 and all(v.bit_count()==2 for v in out)

def test_path_geometry_exact_exchange():
    from axiom_gtc.r39_joint_recovery import PathGeometry
    p=PathGeometry(((1,1,.01),(2,0,.01),(3,2,.1)))
    old=(0,1);new=p.exchange(old)
    assert new==(2,)
    assert p.path(old)[0]==p.path(new)[0]==3
    assert p.path(new)[2]<p.path(old)[2]
    assert p.select([old],3)[0]==2
    assert p.select([old],7) is None

def test_conditional_marginal_on_one_parity():
    stim=pytest.importorskip("stim");pytest.importorskip("ldpc")
    from axiom_gtc.r39_joint_recovery import ConditionalRecovery
    dem=stim.DetectorErrorModel("error(0.1) D0 D1 L0\nerror(0.2) D0\nerror(0.2) D1")
    rec=ConditionalRecovery(dem,(0,))
    p=rec.conditional_marginals(np.array([1]))
    vals=dict(zip(rec.keys,p))
    assert abs(vals[1,1]-(.1*.8)/(.1*.8+.9*.2))<1e-12
    assert abs(vals[1,0]-.2)<1e-12
    for target in (0,1):
        for other in (0,1):
            pred,valid=rec.decode(np.array([target,other]),0)
            assert valid and pred in (0,1)

def test_correlated_idle_explicit_channels():
    stim=pytest.importorskip("stim")
    from axiom_gtc.external_bicycle_qec import translation_parallel_extraction,R18_CROSS2_ORDER
    from axiom_gtc.r38_steady_memory import reduce_redundant_checks,export_steady_memory
    from axiom_gtc.r39_physical_memory import export_r39_memory
    s=translation_parallel_extraction("shear8",ancillas=64,redundant=True,direction_order=R18_CROSS2_ORDER)[0]
    s,_=reduce_redundant_checks(s,30)
    p={"cnot":.004,"prep":.002,"readout":.008,"idle":.0015,"correlated_idle":0.}
    a,old=export_steady_memory(s,"X",3,p,joint=True)
    b,r=export_r39_memory(s,"X",3,p,joint=True)
    assert str(a.circuit)==str(b.circuit) and r["correlated_idle_pairs"]==0
    c,r=export_r39_memory(s,"X",3,{**p,"correlated_idle":.0003},joint=True)
    expected=0;idle=set()
    for ins in a.circuit.flattened():
        if ins.name=="DEPOLARIZE1":idle.update(t.value for t in ins.targets_copy() if t.value<64)
        if ins.name=="TICK":
            expected+=sum(1 for q in idle for v in (q+1,q+8) if v in idle and (v==q+8 or q//8==v//8))
            idle.clear()
    assert expected==r["correlated_idle_pairs"]>0
    kinds=[ins.name for ins in c.circuit.flattened()]
    # Stim canonical name E for correlated error.
    assert sum(k in ("E","CORRELATED_ERROR") for k in kinds)==expected
    assert kinds.count("ELSE_CORRELATED_ERROR")==2*expected
    assert c.circuit.detector_error_model(approximate_disjoint_errors=True).num_detectors==a.circuit.num_detectors
    with pytest.raises(ValueError):export_r39_memory(s,"X",3,{**p,"idle":0.,"correlated_idle":.0003})
