import math
from itertools import product
import numpy as np
import pytest
from axiom_gtc.r36_walk import BlockOracle,DenseWalk,OrbitWalk,lifted,structured_backtrack


def test_exact_integer_certificate_and_arbitrary_complex_state():
    oracle=BlockOracle((2,3,2),38,frozenset({(1,2,1),(0,0,2)}));q=OrbitWalk(oracle);d=DenseWalk(oracle)
    assert sum(q.degeneracy)==oracle.vertices*oracle.n
    assert sum(v for v,m in zip(q.degeneracy,q.marked) if m)==oracle.marked_vertices*oracle.n
    for i,shift in enumerate(q.shift):
        assert q.degeneracy[i]==q.degeneracy[shift] and q.shift[shift]==i
    rng=np.random.default_rng(20261228);s=rng.normal(size=q.dimension)+1j*rng.normal(size=q.dimension);s/=np.linalg.norm(s)
    full=lifted(q,s);assert abs(np.linalg.norm(full)-1)<1e-12
    for _ in range(13):
        s=q.step(s);full=d.step(full);assert np.max(abs(full-lifted(q,s)))<2e-15
        assert abs(q.success(s)-d.success(full))<2e-15
        assert q.norm_error(s)<1e-12


@pytest.mark.parametrize('groups,anchor,marks',[
    ((6,),41,{(0,)}),((3,4),13,{(0,1),(3,2)}),((3,2,1),37,{(1,1,1)}),
    ((3,),4,set()),((2,3),21,set(product(range(3),range(4))))])
def test_complete_search_on_hidden_anchor_and_constraints(groups,anchor,marks):
    o=BlockOracle(groups,anchor,frozenset(marks));q=OrbitWalk(o);d=DenseWalk(o)
    s=q.initial();full=d.initial();n=0.
    assert abs(q.success(s)-o.marked_vertices/o.vertices)<1e-15
    for _ in range(15):
        s=q.step(s);full=d.step(full);n=max(n,q.norm_error(s));assert np.max(abs(full-lifted(q,s)))<2e-14
    assert n<1e-12
    c=structured_backtrack(o);brute=[x for x in range(o.vertices) if o.contains(x)];assert len(brute)==o.marked_vertices
    assert (c['vertex'] in brute) if brute else c['vertex'] is None


def test_reject_non_invariant_dense_oracle_and_require_explicit_structure():
    o=BlockOracle((4,3),26,frozenset({(2,1)}));mask=np.array([o.contains(v) for v in range(o.vertices)],bool)
    assert BlockOracle.from_dense_mask(o.groups,o.anchor,mask)==o
    victim=next(v for v in range(o.vertices) if mask[v]);mask[victim]=False
    with pytest.raises(ValueError,match='not orbit invariant'):BlockOracle.from_dense_mask(o.groups,o.anchor,mask)
    with pytest.raises(TypeError):OrbitWalk(mask)
    with pytest.raises(ValueError,match='budget'):OrbitWalk(BlockOracle((1,)*25,0,frozenset()),max_cells=1000)


def test_phase_interference_not_stochastic_marking():
    oracle=BlockOracle((8,),0x9d,frozenset({(0,)}));q=OrbitWalk(oracle);d=DenseWalk(oracle)
    s=q.initial();p=np.abs(d.initial())**2;best=0.
    for _ in range(25):
        s=q.step(s);p=d.incoherent_step(p);best=max(best,q.success(s))
        assert abs(float(p[d.marked].sum())-1/oracle.vertices)<1e-15
    assert best>0.3 # coherent probability changes; classical squared amplitudes stay uniform


def test_sampled_measurements_and_no_false_membership_claims():
    oracle=BlockOracle((9,),481,frozenset({(0,)}));q=OrbitWalk(oracle);s=q.initial();rng=np.random.default_rng(9)
    for _ in range(25):s=q.step(s)
    p=q.success(s);sample=[q.sample(s,rng) for _ in range(3000)];hit=sum(oracle.contains(v) for v in sample)/len(sample)
    assert abs(hit-p)<.04 and all(0<=v<oracle.vertices for v in sample)
    o=BlockOracle((6,),0,frozenset());q=OrbitWalk(o);assert all(not o.contains(q.sample(q.initial(),rng)) for _ in range(100))


def test_sixty_four_register_support_is_not_dense_state():
    o=BlockOracle((16,24,24),12345678901234567890,frozenset({(8,12,12),(4,12,18)}));q=OrbitWalk(o)
    assert o.vertices==2**64 and q.dimension<100000
    assert q.state_bytes==16*q.dimension and q.state_bytes<2_000_000
    p=q.initial();assert abs(q.success(p)-o.marked_vertices/o.vertices)<1e-14
    for _ in range(6):p=q.step(p)
    assert q.norm_error(p)<1e-12
    with pytest.raises(ValueError,match='dense'):DenseWalk(o)


def test_reversible_predicate_and_padded_gate_algebra():
    from axiom_gtc.r36_walk import logical_oracle_resources,reversible_count_membership,padded_coin_walk_step
    for o in [BlockOracle((2,3),19,frozenset({(1,1),(2,3)})),BlockOracle((4,4),243,frozenset({(0,0)})),BlockOracle((1,),1,frozenset({(0,)}))]:
        assert all(reversible_count_membership(o,i)==o.contains(i) for i in range(o.vertices))
        r=logical_oracle_resources(o);assert r['clean_counter_ancillas']==sum(g.bit_length() for g in o.groups)
        assert int(r['counter_compute_uncompute_mcx_by_controls']['1'])==2*o.n
        nc=1<<r['coin_qubits'];rng=np.random.default_rng(20261230);a=np.zeros((o.vertices,nc),complex);a[:,:o.n]=rng.normal(size=(o.vertices,o.n))+1j*rng.normal(size=(o.vertices,o.n));a/=np.linalg.norm(a)
        for _ in range(5):
            dense=DenseWalk(o).step(a[:,:o.n]);a=padded_coin_walk_step(o,a)
            assert np.max(abs(a[:,:o.n]-dense))<1e-14
            assert np.max(abs(a[:,o.n:]),initial=0)<1e-15
            assert abs(np.linalg.norm(a)-1)<1e-12
