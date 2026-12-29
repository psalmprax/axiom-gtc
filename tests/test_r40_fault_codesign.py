import json
from pathlib import Path
import numpy as np
import pytest
from axiom_gtc.css_code_sector import rank
from axiom_gtc.external_bicycle_qec import translation_parallel_extraction
from axiom_gtc.r40_subset_geometry import candidates,physical_subset,permute_data
from axiom_gtc.r40_fault_recovery import ExactExchange

def test_exact_pair_lookup_and_exchange():
    cols=((1,0,.01),(2,0,.01),(3,1,.2),(1,1,.04),(4,0,.1),(5,0,.1))
    e=ExactExchange(cols)
    for s in range(1,8):
        want={tuple(sorted((i,j))) for i in range(len(cols)) for j in range(i+1,len(cols)) if cols[i][0]^cols[j][0]==s}
        got={tuple(sorted(q)) for q in e.replacements(s) if len(q)==2}
        assert want==got
    cost=np.log([(1-p)/p for d,l,p in cols])
    q=e.optimize((0,1),cost)
    assert e.signature(q)[0]==3
    assert sum(cost[i] for i in q)<sum(cost[i] for i in (0,1))
    assert e.choose([(0,1)],cost,3)[0]==1
    assert e.choose([(0,1)],cost,4) is None

def test_rank_complete_arbitrary_subset_and_layout():
    root=Path(__file__).resolve().parents[1]
    row=json.loads((root/"docs/evidence/axiom-r40-codesign/layout-short-0.json").read_text())
    spec=row["base_spec"]
    v=json.loads((root/"docs/evidence/axiom-r18-fault-geometry/cross-order-finalists.json").read_text())
    order=v[f"parallel-shear8-64-full-cross{spec['order']}"]["order"]
    full=translation_parallel_extraction("shear8",ancillas=64,redundant=True,direction_order=order)[0]
    s,c=physical_subset(full,spec["slots"]);assert s.max_wire==116 and s.code.k==12
    assert s.counts["cnot"]==416 and c["certificate"]["identity_codespace_logical_channel"]
    t,cert=permute_data(s,row["permutation"]);assert t.max_wire==116 and t.code.k==12
    assert cert["identity_codespace_logical_channel"]
    assert t.counts["cnot"]==s.counts["cnot"] and t.counts["idle"]==s.counts["idle"]
    with pytest.raises(ValueError):physical_subset(full,spec["slots"][:-1])
    with pytest.raises(ValueError):permute_data(s,[0]*64)

def test_fault_aware_prior_path_consistency_toy():
    stim=pytest.importorskip("stim");pytest.importorskip("tesseract_decoder");pytest.importorskip("ldpc")
    from axiom_gtc.r40_fault_recovery import FaultAwareRecovery
    from axiom_gtc.r39_joint_recovery import ConditionalRecovery
    joint=stim.DetectorErrorModel("error(0.1) D0 D1 L0\nerror(0.2) D0\nerror(0.2) D1")
    split=stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D0")
    rec=FaultAwareRecovery(joint,split,(0,));old=ConditionalRecovery(joint,(0,))
    for target in (0,1):
        for other in (0,1):
            v,cert=rec.decode_all([target,other]);want,valid=old.decode([target,other],v["split"])
            assert cert["r39_valid"]==valid and v["r39-conditional"]==want
            assert set(v)=={"split","r39-conditional","r40-conditional-path","r40-tempered-path"}
            assert all(q in (0,1) for q in v.values())

def test_qualified_layout_zero_noise():
    stim=pytest.importorskip("stim")
    from axiom_gtc.r39_physical_memory import export_r39_memory
    root=Path(__file__).resolve().parents[1]
    row=json.loads((root/"docs/evidence/axiom-r40-codesign/layout-short-0.json").read_text())
    spec=row["base_spec"]
    v=json.loads((root/"docs/evidence/axiom-r18-fault-geometry/cross-order-finalists.json").read_text())
    order=v[f"parallel-shear8-64-full-cross{spec['order']}"]["order"]
    full=translation_parallel_extraction("shear8",ancillas=64,redundant=True,direction_order=order)[0]
    s,_=physical_subset(full,spec["slots"]);s,_=permute_data(s,row["permutation"])
    for axis in ("X","Z"):
        c,r=export_r39_memory(s,axis,3,dict(cnot=0.,prep=0.,readout=0.,idle=0.,correlated_idle=0.))
        d,l=c.circuit.compile_detector_sampler(seed=401).sample(16,separate_observables=True)
        assert not d.any() and not l.any()
        assert row["audits"][axis]["lower"]==5 and row["uniform_audit"][axis]["lower"]==5
