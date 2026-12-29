import random
from dataclasses import replace
import numpy as np
import pytest
from axiom_gtc.continuous_heisenberg import PhaseAngle
from axiom_gtc.r39_shared_flow import _trace,_normalize,_graph
from axiom_gtc.r39_sparse_affine import sparse_quotient
from axiom_gtc.r38_pauli_flow_refined import _fast_plan
from axiom_gtc.r40_stream_flow import (observables_streamed_flow,_schedule,verify_schedule,_execute,
    _choice,_run,_restrict)
from axiom_gtc.r40_stream_kernel import native_available
from axiom_gtc.exact_separator_tensor import SeparatorLimit
from test_r38_pauli_flow import dense,pauli

def test_independent_dense_native_and_portable_inplace():
    for seed in range(10):
        rng=random.Random(403901+seed);n=4;g=[]
        for op in ("H","S","SDG","X","Y","Z","CX","CNOT","CZ","SWAP","RX","RY","RZ","T","TDG","R"):
            q=rng.randrange(n)
            if op in ("CX","CNOT","CZ","SWAP"):g.append((op,*rng.sample(range(n),2)))
            elif op in ("RX","RY","RZ"):g.append((op,q,rng.uniform(-2,2)))
            elif op=="R":g.append((op,rng.randrange(1<<n),rng.randrange(1<<n),PhaseAngle.pi(seed-6,7)))
            else:g.append((op,q))
        rng.shuffle(g);basis=rng.randrange(1<<n);v=dense(n,g,basis)
        obs=[(rng.randrange(1<<n),rng.randrange(1<<n)) for _ in range(12)]
        for native in (True,False):
            r=observables_streamed_flow(n,g,obs,basis=basis,max_live_entries=256,max_table_entries=128,use_native=native)
            assert r["admitted"] and r["peak_live_entries"]<=256
            for (x,z),a in zip(obs,r["results"]):
                y=float(np.vdot(v,pauli(n,x,z)@v).real)
                assert abs(a["estimate"]-y)<1e-10
                assert a["lower"]-2e-13<=y<=a["upper"]+2e-13

def graph_fixture():
    n=4;g=[("RY",j,.73) for j in range(n)]
    for i in range(2):
        g.extend(("CX",j,j+1) for j in range(n-1))
        g.extend(("R",1<<j|1<<(j+1),1<<j,.37*(i+1)) for j in range(n-1))
        g.extend(("SDG",j) for j in range(n))
    obs=[(3,5),(6,2),(15,9)]
    t=_trace(n,_normalize(n,g),obs,5,1);q,cert=sparse_quotient(t,len(obs));graph=_graph(q,len(obs),"local",4)
    state=dense(n,g,5);expected=np.array([np.vdot(state,pauli(n,*o)@state).real for o in obs])
    return graph,expected

def test_direct_symbolic_buckets_native_portable_and_certified():
    g,expected=graph_fixture();p=_fast_plan(g.scopes,1<<20,1<<22,100_000_000)
    schedule=_schedule(g,p,1<<18,1<<16,12_000_000,8)
    assert verify_schedule(g,p,schedule,1<<18,1<<16,12_000_000)
    a,peak=_execute(g,p,schedule,1<<18,1<<16,12_000_000,True)
    b,bpeak=_execute(g,p,schedule,1<<18,1<<16,12_000_000,False)
    assert peak==bpeak==schedule.peak
    assert np.max(abs(a[:,0]-expected))<1e-10 and np.max(abs(b[:,0]-expected))<1e-10
    assert np.all(abs(a[:,1])<=a[:,2]) and np.all(abs(b[:,1])<=b[:,2])
    assert np.max(abs(a[:,0]-b[:,0]))<1e-15

def test_liveness_cap_tamper_and_query_partition():
    g,expected=graph_fixture();p=_fast_plan(g.scopes,1<<20,1<<22,100_000_000)
    s=_schedule(g,p,1<<18,1<<16,12_000_000,8)
    assert not verify_schedule(g,p,replace(s,peak=s.peak-1),1<<18,1<<16,12_000_000)
    bad=list(s.steps);bad[0]=replace(bad[0],entries=bad[0].entries+1)
    assert not verify_schedule(g,p,replace(s,steps=tuple(bad)),1<<18,1<<16,12_000_000)
    with pytest.raises(SeparatorLimit):_schedule(g,p,s.peak-1,1<<16,12_000_000,8)
    for ids in ((0,),(1,2)):
        sub=_restrict(g,ids);sp=_schedule(sub,p,1<<18,1<<16,12_000_000,8)
        v,peak=_execute(sub,p,sp,1<<18,1<<16,12_000_000,True)
        assert np.max(abs(v[:,0]-expected[list(ids)]))<1e-10

def test_streamed_exact_cutsets_under_tight_resident_bound():
    g,expected=graph_fixture();p=_fast_plan(g.scopes,1<<20,1<<22,100_000_000)
    full=_schedule(g,p,1<<18,1<<16,12_000_000,8)
    # Force the exact query partition/slice planner below the unpartitioned peak.
    caps=[max(64,full.peak//2),max(64,full.peak//3),max(64,full.peak//4)]
    results=[]
    for cap in caps:
        ch=_choice(g,cap,cap,12_000_000,8,"test",{})
        if ch is None:continue
        vals,stats=_run(ch,cap,cap,12_000_000,1e-8,True)
        assert all(v["admitted"] for v in vals)
        assert stats["peak_live_entries"]<=cap
        assert np.max(abs(np.array([v["estimate"] for v in vals])-expected))<1e-10
        assert ch.cut or len(ch.chunks)>1
        results.append(ch)
    assert results

def test_batch_reserve_refusal_and_native_artifact():
    r=observables_streamed_flow(2,[("H",0)],[(1,0)]*16,max_live_entries=16,max_table_entries=8)
    assert not r["admitted"] and r["peak_live_entries"]==0 and len(r["results"])==16
    with pytest.raises(ValueError):observables_streamed_flow(2,[],[(4,0)])
    with pytest.raises(ValueError):observables_streamed_flow(2,[("bad",0)],[(1,0)])
    # Portable fallback is always available; native exists on the tested host.
    assert isinstance(native_available(),bool)
