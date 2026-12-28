import random
from pathlib import Path
import numpy as np
import pytest
from axiom_gtc.continuum_phase_features import PhasePolynomial,ContinuumPhaseFeatures,WideContinuumPhaseFeatures
from axiom_gtc.continuum_phase_dag import PhaseProductDAG
from axiom_gtc.factored_phase_graph_r32 import compile_factor_graph,verify_graph,FactoredPhaseGraph,NativeFactoredPhase,polys_from_plan
from axiom_gtc.wide_phase_geometry_r32 import make_wide_plan,verify_scaled_identity,evaluate_reference
ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64'
def test_exact_component_graph_and_tamper():
    for plan,limit in [(ContinuumPhaseFeatures().plan,87),(WideContinuumPhaseFeatures().plan,85)]:
        g=compile_factor_graph(plan);assert g['component_equivalence'];assert sum(o[0]!='c' for o in g['ops'])<=limit
        assert verify_graph(plan,g['ops'],g['ends'])
        bad=list(g['ends']);bad[0]=bad[8]
        with pytest.raises(ArithmeticError):verify_graph(plan,g['ops'],bad)
def test_random_generic_and_zero_features():
    rng=random.Random(92127);rr=np.random.default_rng(92127)
    for n in range(2,7):
        for i in range(5):
            masks=tuple(rng.randrange(1,1<<n) for _ in range(8));ids=tuple(rng.randrange(4) for _ in masks)
            obs=tuple((rng.randrange(1<<n),rng.randrange(1<<n)) for _ in range(7));p=PhasePolynomial(n,masks,obs,angle_ids=ids);g=FactoredPhaseGraph(p)
            a=rr.normal(size=(5,p.angle_count));u=rr.normal(size=(5,len(obs)));v,d=p.evaluate(a,u);w,h=g.evaluate(a,u)
            assert np.max(abs(v-w))<1e-12 and np.max(abs(d-h))<1e-11
def test_native_scalars_vectors_and_tails():
    lib=LIB/'libphase_factored_r32.so'
    if not lib.exists():pytest.skip('optional native artifact')
    rng=np.random.default_rng(181);a=rng.uniform(-15,15,(387,16));a[:4]=[np.zeros(16),np.full(16,np.pi/2),np.full(16,np.pi),np.full(16,1e3)];u=rng.normal(size=(387,23))
    for p in (ContinuumPhaseFeatures().plan,WideContinuumPhaseFeatures().plan):
        ref,rg=p.evaluate(a,u)
        for typ in ('factor','baseline'):
            for s in ('','_avx2','_avx512'):
                engine=NativeFactoredPhase(p,lib,f'phase_{typ}_{p.n}{s}',baseline=typ=='baseline');v,g=engine.evaluate(a,u)
                assert np.max(abs(v-ref))<1e-12 and np.max(abs(g-rg))<1e-11
                with pytest.raises(ValueError):engine.evaluate(a[:,:15])
        with pytest.raises(ValueError):NativeFactoredPhase(p,lib,f'phase_factor_{64 if p.n==8 else 8}')
def test_scaled_geometry_exact_certificate_and_native():
    base,_=make_wide_plan(64);assert base.polynomials==polys_from_plan(WideContinuumPhaseFeatures().plan)
    rng=np.random.default_rng(933);a=rng.uniform(-.1,.1,(11,16));u=rng.normal(size=(11,23));f0=evaluate_reference(base,a)
    for n in (128,512,1024,4096):
        p,nu=make_wide_plan(n);assert max(nu)==4 and verify_scaled_identity(base,p)
        g=FactoredPhaseGraph(p);v,d=g.evaluate(a,u);r,rg=evaluate_reference(p,a,u)
        assert np.max(abs(v-r))<1e-12 and np.max(abs(d-rg))<1e-9
        assert np.max(abs(v[:,:22]-f0[:,:22]))<1e-12
        assert np.max(abs(v[:,22]-f0[:,22]**(n//64)))<1e-12
        assert sum(o[0]!='c' for o in g.graph['ops'])<=85+(n//64).bit_length()-1
        lib=LIB/'libphase_wide_r32.so'
        if lib.exists():
            e=NativeFactoredPhase(p,lib,f'phase_wide_{n}_avx512');z,zd=e.evaluate(a,u)
            assert np.max(abs(z-r))<1e-12 and np.max(abs(zd-rg))<1e-9
    with pytest.raises(ValueError):make_wide_plan(65)

def test_searched_graph_kernel_candidate():
    from axiom_gtc.factored_phase_graph_r32 import compile_searched_graph
    p=WideContinuumPhaseFeatures().plan;g=compile_searched_graph(p);assert verify_graph(p,g['ops'],g['ends']);assert sum(v[0]!='c' for v in g['ops'])==83
    lib=LIB/'libphase_factored_r32.so'
    if lib.exists():
        a=np.random.default_rng(42).normal(size=(17,16));u=np.random.default_rng(43).normal(size=(17,23));r,rg=p.evaluate(a,u)
        for suffix in ('','_avx2','_avx512'):
            e=NativeFactoredPhase(p,lib,'phase_search_64'+suffix,searched=True);v,d=e.evaluate(a,u);assert np.max(abs(v-r))<1e-12 and np.max(abs(d-rg))<1e-11
