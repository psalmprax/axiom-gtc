import random
from dataclasses import replace
import numpy as np
import pytest
from axiom_gtc.continuous_heisenberg import PhaseAngle
from axiom_gtc.r39_shared_flow import (observables_shared_flow,_normalize,_trace,_graph,_audit,_contract,
    _classes,_join_maps,_chart,verify_shared_chart,Trace)
from axiom_gtc.r39_shared_portfolio import observables_shared_portfolio,_slice_graph,_contract_slices
from axiom_gtc.r39_sparse_affine import sparse_quotient
from axiom_gtc.r38_pauli_flow_refined import _fast_plan
from test_r38_pauli_flow import dense,pauli

def test_independent_dense_query_batch_and_compact_portfolio():
    comparisons=0
    for seed in range(12):
        rng=random.Random(393901+seed);n=4;g=[]
        for op in ("H","S","SDG","X","Y","Z","CX","CNOT","CZ","SWAP","RX","RY","RZ","T","TDG","R"):
            q=rng.randrange(n)
            if op in ("CX","CNOT","CZ","SWAP"):g.append((op,*rng.sample(range(n),2)))
            elif op in ("RX","RY","RZ"):g.append((op,q,rng.uniform(-2,2)))
            elif op=="R":g.append((op,rng.randrange(1<<n),rng.randrange(1<<n),PhaseAngle.pi(seed-6,7)))
            else:g.append((op,q))
        rng.shuffle(g);basis=rng.randrange(1<<n);v=dense(n,g,basis)
        obs=[(rng.randrange(1<<n),rng.randrange(1<<n)) for _ in range(12)]
        for engine in (observables_shared_flow,observables_shared_portfolio):
            result=engine(n,g,obs,basis=basis)
            assert result["admitted"],result
            assert len(result["results"])==len(obs)
            for (x,z),r in zip(obs,result["results"]):
                y=float(np.vdot(v,pauli(n,x,z)@v).real);comparisons+=1
                assert abs(r["estimate"]-y)<1e-10
                assert r["lower"]-2e-13<=y<=r["upper"]+2e-13
    assert comparisons==288

def test_partitions_are_intersection_not_cross_query_mixture():
    a,ua=_classes(((0,),(1,),(0,),(1,)))
    b,ub=_classes(((0,),(0,),(1,),(1,)))
    joined,aa,bb=_join_maps(a,b)
    assert len(set(joined))==4
    for j in range(4):assert (aa[joined[j]],bb[joined[j]])==(a[j],b[j])
    assert _join_maps(a,a)[0]==a
    assert _join_maps(a,(0,)*4)[0]==a

def test_terminal_query_specific_contradiction_certificate():
    t=Trace(2,2,(),((2,0b10),(2,0),(4,0b01)))
    repl,free,valid=_chart(t,2,True)
    assert valid==1 and verify_shared_chart(2,t.rows,repl,free,valid,2)
    assert not verify_shared_chart(2,t.rows,repl,free,3,2)
    bad=dict(repl);bad[1]=(bad[1][0],bad[1][1]^1)
    assert not verify_shared_chart(2,t.rows,bad,free,valid,2)

def test_sparse_quotient_and_coherent_slices_independent_dense():
    n=4;g=[("RY",j,.73) for j in range(n)]
    for i in range(2):
        g.extend(("CX",j,j+1) for j in range(n-1))
        g.extend(("R",1<<j|1<<(j+1),1<<j,.37*(i+1)) for j in range(n-1))
        g.extend(("SDG",j) for j in range(n))
    obs=[(3,5),(6,2),(15,9)]
    t=_trace(n,_normalize(n,g),obs,5,1);q,cert=sparse_quotient(t,len(obs))
    assert cert["eliminated_constraints"]>0
    graph=_graph(q,len(obs),"local",4);p=_fast_plan(graph.scopes,1<<16,1<<19,12_000_000)
    stats=_audit(graph,p,1<<19,12_000_000)
    assert stats["estimated_ring_products"]<=stats["independent_batch_products"]
    assert stats["peak_live_entries"]<=stats["independent_batch_peak_live"]
    v=dense(n,g,5);expected=np.array([np.vdot(v,pauli(n,*o)@v).real for o in obs])
    actual,imag,e=_contract(graph,p)
    assert np.max(abs(actual-expected))<1e-10 and np.all(abs(imag)<=e)
    cut=tuple(p.operations[j][0] for j in range(min(2,len(p.operations))))
    sliced=_slice_graph(graph,cut,[0]*len(cut));sp=_fast_plan(sliced.scopes,1<<16,1<<19,12_000_000)
    _audit(sliced,sp,1<<19,12_000_000)
    sv,si,se=_contract_slices(graph,sp,cut)
    assert np.max(abs(sv-expected))<1e-10 and np.all(abs(si)<=se)
    # Mutating a query-class map must be refused by the independent audit.
    index=next(j for j,r in enumerate(graph.specs) if len(r.signatures)>1)
    rr=graph.specs[index];labels=list(rr.labels);labels[0]=(labels[0]+1)%len(rr.signatures)
    specs=list(graph.specs);specs[index]=replace(rr,labels=tuple(labels))
    with pytest.raises(AssertionError):_audit(replace(graph,specs=tuple(specs)),p,1<<19,12_000_000)

def test_duplicate_readouts_and_disjoint_native_wire_cones():
    n=8;g=[("RY",6,.61),("CX",6,7),("RX",0,.92),("CZ",0,1),("RZ",0,.5)]
    obs=[(1,0),(0,1),(1,0),(0,0)]
    v=dense(n,g,1<<7);r=observables_shared_portfolio(n,g,obs,basis=1<<7)
    assert r["admitted"] and r["deduplicated"]==1
    assert r["results"][0]==r["results"][2]
    for o,x in zip(obs,r["results"]):assert abs(x["estimate"]-np.vdot(v,pauli(n,*o)@v).real)<1e-10
    with pytest.raises(ValueError):observables_shared_portfolio(2,[("bad",0)],[(1,0)])
    with pytest.raises(ValueError):observables_shared_flow(2,[],[(4,0)])
    with pytest.raises(ValueError):observables_shared_flow(2,[],[])
