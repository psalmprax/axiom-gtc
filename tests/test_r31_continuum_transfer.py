"""Actual transfer adapter's exact two-color scope and independent small replay."""
import sys
from pathlib import Path
import numpy as np
import pytest
from importlib.util import find_spec
from unittest import SkipTest
if find_spec("scipy") is None:
    raise SkipTest("optional dependency scipy unavailable")
if find_spec("qiskit") is None:
    raise SkipTest("optional dependency qiskit unavailable")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark_r31_continuum_transfer import partitions,Transported,hand_expectation
from axiom_gtc.continuum_phase_features import ContinuumPhaseFeatures,WideContinuumPhaseFeatures

def test_two_colorings_complete_and_commuting():
    for engine,expected in [(ContinuumPhaseFeatures(),2),(WideContinuumPhaseFeatures(),4)]:
        obs=engine.plan.observables
        rows=list(partitions(obs));assert len(rows)==expected
        for g in rows:
            assert sorted(g[0]+g[1])==list(range(23))
            for group in g:
                assert all(((obs[i][0]&obs[j][1]).bit_count()+(obs[i][1]&obs[j][0]).bit_count())%2==0 for i in group for j in group)

def test_transported_random_actual_parameter_angle_replay():
    src=ContinuumPhaseFeatures().plan
    for groups in partitions(src.observables):
        route=Transported(src,None,groups)
        rng=np.random.default_rng(20261228);a=rng.normal(size=(4,16));u=rng.normal(size=(4,23))
        f,g=route.evaluate(a,u);ref,rg=hand_expectation(a,src.masks,src.angle_ids,src.observables,8,u)
        assert np.max(abs(f-ref))<1e-12
        assert np.max(abs(g-rg))<1e-12
        assert np.max(abs(route.native_check(a)-ref))<1e-12
        assert np.max(abs(-f-ref))>1.e-2
