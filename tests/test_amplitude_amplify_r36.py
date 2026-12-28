import itertools
from fractions import Fraction
import random

import numpy as np
import pytest

from axiom_gtc.amplitude_amplify_r36 import (
    SearchFamily, ExactOrbitTable, all_gates, identity, circuit_rows, independent_rows,
    encode_word, decode_word, orbit_coefficients, orbit_amplify, dense_amplify,
    unknown_fraction_search, classical_first, classical_random, dense_measure,
)


def test_coherent_complex_state_two_orbit_and_global_phase():
    rng=np.random.default_rng(5501)
    for n in (1,2,17,64):
        v=rng.normal(size=n)+1j*rng.normal(size=n)
        v/=np.linalg.norm(v)
        masks=[np.zeros(n,dtype=bool),np.ones(n,dtype=bool),rng.random(n)<.37]
        for mask in masks:
            for k in (0,1,2,7,15,37):
                a=dense_amplify(v,mask,k)
                b=orbit_amplify(v,mask,k)
                assert np.max(np.abs(a-b))<1e-11
                assert abs(np.linalg.norm(a)-1)<1e-11
                if mask.all():
                    assert np.max(np.abs(a-(-1)**k*v))<1e-11
                if not mask.any():
                    assert np.max(np.abs(a-v))<1e-11


def test_complex_initialization_and_multiple_marked_states():
    psi=np.array([1,1j,2j,-2,3+1j,-3],dtype=complex)
    psi/=np.linalg.norm(psi)
    mask=np.array([False,True,True,False,True,False])
    p=float(np.linalg.norm(psi[mask])**2)
    for k in (0,1,5,9):
        got=dense_amplify(psi,mask,k)
        g,b=orbit_coefficients(p,k)
        assert np.allclose(got[mask],g*psi[mask]/np.sqrt(p),atol=1e-12)
        assert np.allclose(got[~mask],b*psi[~mask]/np.sqrt(1-p),atol=1e-12)


def test_exact_count_weighted_mass_and_independent_oracle():
    rng=random.Random(5502)
    gates=all_gates(3)
    for length in (1,2,3,4):
        for _ in range(4):
            weights=tuple(tuple(rng.randrange(1,6) for _ in gates) for _ in range(length))
            target=independent_rows(3,gates,tuple(rng.randrange(len(gates)) for _ in weights))
            f=SearchFamily(3,gates,weights,target)
            table=ExactOrbitTable(f)
            count=mass=0
            for word in itertools.product(range(len(gates)),repeat=length):
                assert circuit_rows(3,gates,word)==independent_rows(3,gates,word)
                assert decode_word(encode_word(word,len(gates)),len(gates),length)==word
                if f.verify(word):
                    count+=1
                    mass+=__import__("math").prod(weights[d][i] for d,i in enumerate(word))
            assert table.count==count and table.mass==mass
            assert table.probability==Fraction(mass,f.denominator)
            for _ in range(12):
                assert f.verify(table.sample(True,rng))
                if mass<f.denominator:
                    assert not f.verify(table.sample(False,rng))


def test_conditional_sampling_matches_weighted_distribution():
    gates=all_gates(3)
    weights=((1,2,3,4,5,6),(6,5,4,3,2,1))
    f=SearchFamily(3,gates,weights,identity(3))
    table=ExactOrbitTable(f)
    # Identity after two CNOT gates requires repeating a gate.
    assert table.count==len(gates)
    expected=np.array([a*b for a,b in zip(*weights)],float);expected/=expected.sum()
    rng=random.Random(5510)
    counts=np.zeros(len(gates))
    for _ in range(10000):
        a,b=table.sample(True,rng)
        assert a==b
        counts[a]+=1
    assert np.max(np.abs(counts/counts.sum()-expected))<.025


def test_unknown_fraction_actual_coherent_measurements_and_empty_control():
    gates=all_gates(3)
    weights=(tuple(1 for _ in gates),)*3
    target=circuit_rows(3,gates,(0,1,2))
    f=SearchFamily(3,gates,weights,target)
    initial,marked=f.dense_oracle()
    table=ExactOrbitTable(f)
    r=unknown_fraction_search(f,lambda k,r:dense_measure(initial,marked,k,f,r),9401)
    assert r["phase_queries"]==sum(r["rounds"]) and r["checks"]==len(r["rounds"])
    assert r["success"] and f.verify(r["word"])
    assert f.verify(table.sample(True,random.Random(1)))
    assert f.verify(classical_first(f)["word"])
    c=classical_random(f,9401,r["phase_queries"]+r["checks"])
    assert c["queries"]<=r["phase_queries"]+r["checks"]
    empty=SearchFamily(3,gates,(weights[0],),identity(3))
    table=ExactOrbitTable(empty)
    assert table.count==0
    with pytest.raises(ValueError,match="empty orbit"):
        table.sample(True,random.Random(1))
    r=unknown_fraction_search(empty,table.measure,9402,max_rounds=4)
    assert not r["success"] and r["checks"]==4 and r["word"] is None
    for budget in (1,2,7):
        r=unknown_fraction_search(empty,table.measure,9402,max_rounds=24,query_budget=budget)
        assert not r["success"] and r["phase_queries"]+r["checks"]==budget
    allmarked=SearchFamily(2,((0,1),),((1,),),(1,3))
    table=ExactOrbitTable(allmarked)
    assert table.probability==1
    with pytest.raises(ValueError,match="empty orbit"):
        table.sample(False,random.Random(1))


def test_one_exact_rotation_and_two_orbit_matrix():
    # Two distinct marked states, each carrying probability 1/8; general
    # nonuniform complex amplitudes with total good mass exactly 1/4.
    v=np.sqrt(np.array([1/8,1/8,1/4,1/2],float))*np.array([1,1j,-1,-1j])
    mask=np.array([True,True,False,False])
    good=np.where(mask,v,0)/.5
    bad=np.where(~mask,v,0)/np.sqrt(.75)
    # Independently construct both reflection matrices and test the invariant basis.
    oracle=np.diag(np.where(mask,-1,1))
    diffusion=2*np.outer(v,v.conj())-np.eye(4)
    G=diffusion@oracle
    basis=np.stack([good,bad],axis=1)
    expected=np.array([[.5,np.sqrt(.75)],[-np.sqrt(.75),.5]])
    assert np.allclose(G@basis,basis@expected,atol=1e-12)
    out=dense_amplify(v,mask,1)
    assert np.allclose(out,good,atol=1e-12)


def test_controls_and_resource_caps():
    v=np.ones(2,dtype=complex)/np.sqrt(2);m=np.array([True,False])
    with pytest.raises(ValueError):
        dense_amplify(2*v,m,1)
    with pytest.raises(ValueError):
        dense_amplify(v,m.astype(int),1)
    with pytest.raises(ValueError):
        orbit_coefficients(-.1,1)
    with pytest.raises(ValueError):
        orbit_amplify(v,m,-1)
    f=SearchFamily(3,all_gates(3),((1,)*6,)*5,identity(3))
    with pytest.raises(ValueError,match="dense candidate cap"):
        f.dense_oracle(candidate_cap=1)
    with pytest.raises(ValueError,match="table state cap"):
        ExactOrbitTable(f,state_cap=1)
    with pytest.raises(ValueError,match="invalid gate"):
        SearchFamily(3,((0,0),),((1,),),identity(3))
    with pytest.raises(ValueError,match="positive integer"):
        SearchFamily(3,all_gates(3),((0,)*6,),identity(3))
