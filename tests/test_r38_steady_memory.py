import pytest
from importlib.util import find_spec
from unittest import SkipTest
if find_spec("stim") is None:
    raise SkipTest("optional dependency stim unavailable")
import stim
from axiom_gtc.external_bicycle_qec import translation_parallel_extraction,R18_CROSS2_ORDER,bb_native_extraction
from axiom_gtc.r38_steady_memory import export_steady_memory,reduce_redundant_checks
from axiom_gtc.independent_stim_memory import export_stim_memory,projected_dem_marginals

def profiles(p,idle=0.):
    return {"cnot":p,"prep":p,"readout":p,"idle":idle,"correlated_idle":0.}

@pytest.fixture(scope="module")
def cross():
    return translation_parallel_extraction("shear8",ancillas=64,redundant=True,direction_order=R18_CROSS2_ORDER)[0]

@pytest.fixture(scope="module")
def bb():
    return bb_native_extraction()[0]

@pytest.mark.parametrize("keep,wires,cnots",[(28,120,448),(30,124,480),(32,128,512)])
def test_rank_resources(cross,keep,wires,cnots):
    s,cert=reduce_redundant_checks(cross,keep)
    assert cert["certificate"]["identity_codespace_logical_channel"]
    assert s.max_wire==wires and s.counts["cnot"]==cnots
    assert s.code==cross.code
    assert len(cert["selected_original_slots"])==2*keep
    assert set(range(52))<=set(cert["selected_original_slots"])

@pytest.mark.parametrize("axis",["X","Z"])
@pytest.mark.parametrize("kind",["cross","bb","reduced"])
def test_equivalence_and_noiseless(request,kind,axis):
    s=request.getfixturevalue("cross" if kind=="reduced" else kind)
    if kind=="reduced":s,_=reduce_redundant_checks(s,28)
    a=export_stim_memory(s,axis,3,profiles(.005),joint=False)
    b,r=export_steady_memory(s,axis,3,profiles(.005))
    aa=projected_dem_marginals(a.circuit.detector_error_model());bb=projected_dem_marginals(b.circuit.detector_error_model())
    assert aa.keys()==bb.keys()
    assert max(abs(aa[j]-bb[j]) for j in aa)<1e-14
    assert r["cnot"]==3*s.counts["cnot"] and r["prep"]==3*s.counts["prep"] and r["readout"]==3*s.counts["readout"]
    assert r["idle"]==3*s.counts["idle"]-3*s.n
    assert r["extraction_ticks"]==3*len(s.ticks)-2
    z,_=export_steady_memory(s,axis,3,profiles(0.))
    d,l=z.circuit.compile_detector_sampler(seed=38).sample(48,separate_observables=True)
    assert not d.any() and not l.any()

def test_isolated_incidence_and_bad_profiles(cross):
    p=profiles(.005,.007)
    a=export_stim_memory(cross,"X",3,p,joint=True)
    b,_=export_steady_memory(cross,"X",3,p,joint=True,fused=False,fold_final=False)
    aa=projected_dem_marginals(a.circuit.detector_error_model());bb=projected_dem_marginals(b.circuit.detector_error_model())
    assert aa==bb
    with pytest.raises(ValueError):reduce_redundant_checks(cross,25)
    with pytest.raises(ValueError):reduce_redundant_checks(cross,33)
    with pytest.raises(ValueError):export_steady_memory(cross,"Z",3,{**p,"correlated_idle":.001})
    with pytest.raises(ValueError):export_steady_memory(cross,"Y",3,p)
