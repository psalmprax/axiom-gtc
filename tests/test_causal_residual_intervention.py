import numpy as np
from axiom_gtc.causal_residual_intervention import *
from axiom_gtc.coherent_amplitude_phase_r33 import pauli_poly
from axiom_gtc.continuum_phase_features import EDGES

def test_diagonal_old_residual_exact_polynomials():
    obs=[(1,0),(3,2),(0,17),(5,5),(0,255),(128,17)]
    for o in obs:assert intervention_poly(o,EDGES,'zz','E')==pauli_poly(o,EDGES)
    for o in ((0,1),(0,19),(0,255)):
        assert all(intervention_poly(o,EDGES,'zz',m)==pauli_poly(o,EDGES) for m in MODES)

def test_density_intervention_and_gradient():
    rng=np.random.default_rng(4101);x=rng.normal(size=(2,8));th=rng.normal(size=16);obs=((1,0),(3,2),(0,17),(5,5),(128,17))
    d=rng.normal(size=th.shape);d/=np.linalg.norm(d);u=rng.normal(size=(2,len(obs)))
    for design in ('zz','interleaved'):
        for mode in MODES:
            f=CausalResidual(obs,EDGES,design,mode)
            a=f.angles(x,th);ref=np.array([[density_readout(density_reference(z,EDGES,design,mode),o) for o in obs] for z in a])
            assert np.max(abs(f.features(x,th)-ref))<1e-12
            dx,dt=f.joint_gradient(x,th,u)
            fd=np.sum((f.features(x,th+1e-6*d)-f.features(x,th-1e-6*d))*u)/2e-6
            assert abs(fd-dt@d)<2e-8

def test_controlled_flip_separability():
    edges=((0,1),)*8;a=np.zeros(16);a[0]=np.pi/2
    # Odd single CNOT effective by interleaving topology: use full ring.
    edges=tuple((i,(i+1)%8) for i in range(8))
    r=density_reference(a,edges,'interleaved','C')
    pt=r.reshape(2,128,2,128).transpose(2,1,0,3).reshape(256,256)
    assert np.min(np.linalg.eigvalsh(pt))>=-1e-12
    assert abs(np.trace(r)-1)<1e-12
    e=density_reference(a,edges,'interleaved','E')
    pt=e.reshape(2,128,2,128).transpose(2,1,0,3).reshape(256,256)
    assert np.min(np.linalg.eigvalsh(pt))<-.4

def test_partial_coherence_dose():
    rng=np.random.default_rng(4113);x=rng.normal(size=(1,8));th=rng.normal(size=16);obs=((1,0),(3,2),(0,17),(5,5),(128,17))
    f=CausalResidual(obs,EDGES,'zz','E');a=f.angles(x,th)[0]
    for eta in (1.,.75,.25,0.):
        q=ZZCoherenceDose(f,eta);rho=zz_dose_density(a,EDGES,eta);ref=np.array([density_readout(rho,o) for o in obs])
        assert np.max(abs(q.features(x,th)[0]-ref))<1e-12
    c=CausalResidual(obs,EDGES,'zz','C');assert np.max(abs(ZZCoherenceDose(f,0.).features(x,th)-c.features(x,th)))<1e-12

def test_bell_pair_and_classical_flip():
    # One active CNOT on |+0>, remaining CNOTs act on zero spectators.
    edges=((0,1),)+((2,3),)*7;ang=np.zeros(16);ang[0]=np.pi/2
    e=density_reference(ang,edges,'interleaved','E');c=density_reference(ang,edges,'interleaved','C')
    # The prepared phase gives a phase-twisted Bell pair on wires 0,1.
    assert abs(e[0,3])>.49 and abs(c[0,3])<1e-14
    assert np.max(abs(np.diag(e)-np.diag(c)))<1e-14
    assert abs(np.trace(c@c)-.5)<1e-12
