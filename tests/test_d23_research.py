import numpy as np
import pytest
from axiom_gtc.d23_symplectic_fault_matrix import construct,audit,gf2_rank
from axiom_gtc.d23_coherent_control import code,knill_laflamme,local_channel,channel,ideal_terminal,metrics
from axiom_gtc.d23_single_shot import BoundedShadow,confinement,encode

def test_independent_symplectic_literal_faults():
    stim=pytest.importorskip("stim")
    c=stim.Circuit("R 0 1\nX_ERROR(0.1) 0\nCX 0 1\nM(0.01) 0 1\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    cols,basis=construct(c)
    assert {(f.paulis,f.qubits,f.detector,f.logical) for f in cols}=={("X",(0,),0,1),("M",(0,),1,0),("M",(1,),1,1)}
    assert len(basis)==3
    assert audit(cols)["upper"]==1
    assert gf2_rank([f.detector|(f.logical<<1) for f in cols])==2

def test_live_measurement_refused():
    stim=pytest.importorskip("stim")
    c=stim.Circuit("R 0\nX_ERROR(.1) 0\nM 0\nH 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.raises(ValueError,match="live nonreset"):construct(c)

def test_kraus_and_knill_laflamme():
    s,v,corr,psi=code()
    a=knill_laflamme(v)
    assert a["single_error_pair_count"]==256
    assert a["maximum_nonscalar_residual"]<1e-12
    assert a["negative_control"]["nonscalar_residual"]>.5
    rho=np.outer(psi,psi.conj())
    for name in ("coherent","coherent_twirl","damping","damping_twirl","depolarizing"):
        k=local_channel(name,.02)
        assert np.allclose(sum(x.conj().T@x for x in k),np.eye(2))
        r=ideal_terminal(channel(rho,k,(2,),6),s,corr)
        assert metrics(r,psi)["entanglement_infidelity"]<1e-12

def test_real_schedule_confinement_and_shadow(monkeypatch):
    from pathlib import Path
    for dependency in ("stim", "ldpc", "scipy", "pymatching", "tesseract_decoder"):
        pytest.importorskip(dependency)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from benchmark_d23_symplectic import schedule, ARMS
    q=schedule(ARMS[0]);a=confinement(q,1)
    assert a[0]["kappa"]==.5
    s=BoundedShadow(q,radius=1,readout_radius=0)
    for x,z in [(1<<i,0) for i in range(q.n)]+[(0,1<<i) for i in range(q.n)]:
        dx,dz,valid=s.decode(encode(x,s.xcols)^encode(z,s.zcols))
        assert valid
        r=s.ideal(x^dx,z^dz)
        assert r["resolved"] and not r["logical"] and r["residual_split_weight"]==0
