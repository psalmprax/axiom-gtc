import numpy as np
from itertools import product
from axiom_gtc.r38_dependency_geometry import *

def test_correlated_latent_exact():
    rng=np.random.default_rng(42);k=rng.random((6,8,8,8));k/=k.sum(-1,keepdims=True)
    q=expr('p',var(0),var(1));e=expr('x',q,q)
    xs=np.array([[1,2],[4,7],[0,0]])
    a=factor_marginals(e,xs,k);b=latent_reference(e,xs,k)
    assert np.max(abs(a-b))<1e-12
    assert np.max(abs(a-independent_marginals(e,xs,k)))>1e-3
    r=expr('s',expr('a',q,var(0)),q)
    assert np.max(abs(factor_marginals(r,xs,k)-latent_reference(r,xs,k)))<1e-12

def test_independent_tree_agrees():
    rng=np.random.default_rng(43);k=rng.random((6,8,8,8));k/=k.sum(-1,keepdims=True)
    e=expr('a',expr('o',var(0),var(1)),expr('x',var(1),const(7)))
    xs=np.array([[1,2],[4,7],[0,0]])
    assert np.max(abs(factor_marginals(e,xs,k)-independent_marginals(e,xs,k)))<1e-12

def test_independent_verification():
    x,y,z=map(var,range(3));xs=np.array(list(product(range(8),repeat=3)))
    for op in OPS:
        u=expr(op,x,expr('s',y,z));assert np.array_equal(verify_values(u,xs),ripple_word(u,xs))
    e=expr('s',expr('p',x,y),y);assert certify(e,x,xs)==(True,None)
    good,w=certify(e,y,xs);assert not good and w['original']!=w['candidate']

def test_bounded_refusal():
    rng=np.random.default_rng(43);k=rng.random((6,8,8,8));k/=k.sum(-1,keepdims=True)
    e=expr('a',expr('o',var(0),var(1)),expr('x',var(1),const(7)))
    try:factor_marginals(e,np.array([[1,2]]),k,cap=64)
    except OverflowError:return
    assert False

def test_shared_joint_candidate_equivalence():
    rng=np.random.default_rng(4301);k=rng.random((6,8,8,8));k/=k.sum(-1,keepdims=True)
    x,y,z=map(var,range(3));xs=np.array([[1,2,3],[4,7,0],[0,0,7]])
    u=expr('o',x,y);v=expr('x',u,z);w=expr('a',u,v)
    candidates=[expr(op,a,b) for op,a,b in product(OPS,(u,v,w,x),(u,v,w,z))]
    for c,p in zip(candidates,shared_candidate_marginals(candidates,xs,k)):
        assert np.max(abs(p-factor_marginals(c,xs,k)))<1e-12

def test_cached_shared_joint_candidate_equivalence():
    rng=np.random.default_rng(4302);k=rng.random((6,8,8,8));k/=k.sum(-1,keepdims=True)
    x,y,z=map(var,range(3));xs=np.array([[1,2,3],[4,7,0],[0,0,7]])
    u=expr('o',x,y);v=expr('x',u,z);w=expr('a',u,v)
    candidates=[expr(op,a,b) for op,a,b in product(OPS,(u,v,w,x),(u,v,w,z))]
    for c,p in zip(candidates,cached_shared_candidate_marginals(candidates,xs,k)):
        assert np.max(abs(p-factor_marginals(c,xs,k)))<1e-12
