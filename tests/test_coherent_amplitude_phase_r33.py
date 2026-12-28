from pathlib import Path
import numpy as np
import pytest
from axiom_gtc.coherent_amplitude_phase_r33 import *
from axiom_gtc.analytic_transformer_r33 import AnalyticTransformer
ROOT=Path(__file__).resolve().parents[1]
def test_dense_coherent_and_product():
    pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector,Pauli
    rng=np.random.default_rng(42);obs=all_low_weight_observables();selected=tuple(obs[i] for i in rng.choice(len(obs),23,replace=False));angles=rng.normal(size=(5,16));up=rng.normal(size=(5,23))
    for mode in ('entangled','product'):
        p=compile_coherent(selected,mode=mode);v,g=p.evaluate(angles,up);rows=[]
        for a in angles:
            q=QuantumCircuit(8)
            for i in range(8):q.ry(a[i],i);q.rz(a[i] if mode=='entangled' else a[8+i],i)
            if mode=='entangled':
                for i,(l,r) in enumerate(EDGES):q.rzz(a[8+i],l,r)
            s=Statevector.from_instruction(q)
            rows.append([s.expectation_value(Pauli(''.join('IXZY'[((x>>j)&1)+2*((z>>j)&1)] for j in reversed(range(8))))).real for x,z in selected])
        assert np.max(abs(v-rows))<1e-12
        for j in range(16):
            plus=angles.copy();minus=angles.copy();plus[:,j]+=1e-5;minus[:,j]-=1e-5
            fd=np.sum((p.evaluate(plus)-p.evaluate(minus))*up,axis=1)/2e-5
            assert np.max(abs(fd-g[:,j]))<1e-8
def test_axial_bloch_and_interference_negative_controls():
    # Rz(b)Ry(b) has Bloch vector (sin b cos b,sin² b,cos b).
    p=compile_coherent(((1,0),(1,1),(0,1)),edges=EDGES,mode='entangled')
    a=np.zeros((1,16));a[0,0]=.51
    v=p.evaluate(a)[0];assert np.max(abs(v-[np.sin(.51)*np.cos(.51),np.sin(.51)**2,np.cos(.51)]))<1e-12
    a[0,8]=.7;a[0,1]=.9
    q=compile_coherent(((1,0),(1,1),(0,1)),mode='interference_ablation')
    assert np.max(abs(q.evaluate(a)-p.evaluate(a)))>1e-3
def test_full_model_gradient_entangled_and_residual():
    from axiom_gtc.continuum_phase_features import WideContinuumPhaseFeatures
    from axiom_gtc.continuum_phase_dag import PhaseProductDAG
    rng=np.random.default_rng(42);path=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide/qtransformer-checkpoints-wide-phase.npz'
    w=dict(np.load(path,allow_pickle=False));e0=WideContinuumPhaseFeatures();e0.plan=PhaseProductDAG(e0.plan)
    e=CoherentAmplitudeFeatures(all_low_weight_observables()[::14][:23]);aug=AugmentedPhaseFeatures(e0,e)
    w['block2.ffn.output.weight']=np.concatenate((w['block2.ffn.output.weight'],rng.normal(0,.1,(32,23))),axis=1)
    model=AnalyticTransformer(w,aug);x=rng.integers(27,size=(2,6));y=rng.integers(27,size=x.shape);mask=np.ones_like(x,bool);loss,g=model.loss_grad(x,y,mask)
    def objective():
        l=model.forward(x);l-=l.max(-1,keepdims=True);return np.mean(np.log(np.exp(l).sum(-1))-np.take_along_axis(l,y[...,None],-1)[...,0])
    for k,v in model.w.items():
        ix=tuple(rng.integers(i) for i in v.shape);old=v[ix];v[ix]=old+1e-5;xp=objective();v[ix]=old-1e-5;xm=objective();v[ix]=old;assert abs((xp-xm)/2e-5-g[k][ix])<1e-7
def test_learned_residual_gradient():
    from axiom_gtc.continuum_phase_features import WideContinuumPhaseFeatures
    rng=np.random.default_rng(42);w=dict(np.load(ROOT/'docs/evidence/axiom-ir-r6-continuum-wide/qtransformer-checkpoints-wide-phase.npz'))
    w['block2.ffn.residual.weight']=rng.normal(0,.2,(18,8));w['block2.ffn.residual.bias']=np.zeros(18);w['block2.ffn.output.weight']=np.concatenate((w['block2.ffn.output.weight'],rng.normal(0,.1,(32,18))),axis=1)
    model=AnalyticTransformer(w,WideContinuumPhaseFeatures());x=rng.integers(27,size=(2,6));y=rng.integers(27,size=x.shape);mask=np.ones_like(x,bool);loss,g=model.loss_grad(x,y,mask)
    for k in ('block2.ffn.residual.weight','block2.ffn.residual.bias','block2.ffn.circuit.theta'):
        ix=tuple(rng.integers(i) for i in model.w[k].shape);a=model.w[k];v=a[ix];a[ix]=v+1e-5;up=model.loss_grad(x,y,mask)[0];a[ix]=v-1e-5;dn=model.loss_grad(x,y,mask)[0];a[ix]=v;assert abs((up-dn)/2e-5-g[k][ix])<1e-7

def test_adaptive_product_start_dense_and_strength_gradient():
    pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector,Pauli
    rng=np.random.default_rng(42);obs=all_low_weight_observables()[::14][:23];x=rng.uniform(-1,1,(4,8));theta=rng.normal(size=16);raw=rng.normal(0,.3,8);up=rng.normal(size=(4,23))
    ent=AdaptiveCoherenceFeatures(obs,mode='adaptive-entangled');local=AdaptiveCoherenceFeatures(obs,mode='adaptive-local')
    assert np.max(abs(ent.features_with_parameters(x,theta,np.zeros(8))-local.features_with_parameters(x,theta,np.zeros(8))))<1e-12
    a,base,gamma=ent.angles(x,theta,raw);rows=[]
    for b in a:
        q=QuantumCircuit(8)
        for i in range(8):q.ry(b[i],i);q.rz(b[8+i],i)
        for j,(i,k) in enumerate(EDGES):q.rzz(b[16+j],i,k)
        s=Statevector.from_instruction(q);rows.append([s.expectation_value(Pauli(''.join('IXZY'[((u>>i)&1)+2*((v>>i)&1)] for i in reversed(range(8))))).real for u,v in obs])
    assert np.max(abs(ent.features_with_parameters(x,theta,raw)-rows))<1e-12
    for engine in (ent,local):
        dx,dt,dg=engine.gradient_with_parameters(x,theta,raw,up)
        for var,grad in ((theta,dt),(raw,dg)):
            for j in range(len(var)):
                old=var[j];var[j]=old+1e-5;plus=np.sum(engine.features_with_parameters(x,theta,raw)*up);var[j]=old-1e-5;minus=np.sum(engine.features_with_parameters(x,theta,raw)*up);var[j]=old
                assert abs((plus-minus)/2e-5-grad[j])<1e-7
