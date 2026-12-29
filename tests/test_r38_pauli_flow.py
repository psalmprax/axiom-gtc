import random
from dataclasses import replace
import numpy as np
import pytest
from axiom_gtc.continuous_heisenberg import PhaseAngle
from axiom_gtc.r38_pauli_flow import expectation_flow,_chart,verify_chart,_verify_plan,_contract,_trace
from axiom_gtc.r38_pauli_flow_refined import (
    expectation_flow_refined,expectation_flow_portfolio,observables_flow,_trace_rolling,
    _recipes,_fast_plan,_tables,
)
from axiom_gtc.exact_separator_tensor import _build_plan

I=np.eye(2,dtype=complex);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]],complex)
Z=np.diag([1.,-1.]).astype(complex);H=(X+Z)/np.sqrt(2);S=np.diag([1.,1j]);SDG=S.conj()
def pauli(n,x,z):
    p=np.array([[1.]],complex)
    for j in reversed(range(n)):p=np.kron(p,(I,X,Z,Y)[((x>>j)&1)+2*((z>>j)&1)])
    return p
def dense(n,gates,basis):
    v=np.eye(1<<n,dtype=complex)[:,basis]
    for g in gates:
        op,*w=g
        if op in ("CX","CNOT","CZ","SWAP"):
            a,b=w;m=np.zeros((1<<n,1<<n),complex)
            for x in range(1<<n):
                y=x;sign=1
                if op in ("CX","CNOT"):y^=((x>>a)&1)<<b
                elif op=="CZ":sign=1-2*((x>>a&1)*(x>>b&1))
                else:
                    if (x>>a&1)!=(x>>b&1):y^=(1<<a)|(1<<b)
                m[y,x]=sign
        elif op in ("RX","RY","RZ","R","T","TDG"):
            if op=="R":x,z,theta=w
            else:
                q=w[0];x=(1<<q) if op in ("RX","RY") else 0
                z=(1<<q) if op in ("RY","RZ","T","TDG") else 0
                theta=(np.pi/4 if op=="T" else -np.pi/4) if op in ("T","TDG") else w[1]
            if isinstance(theta,PhaseAngle):theta=theta.as_float()
            m=np.cos(theta/2)*np.eye(1<<n)-1j*np.sin(theta/2)*pauli(n,x,z)
        else:
            m=np.array([[1.]],complex)
            for j in reversed(range(n)):
                m=np.kron(m,{"H":H,"S":S,"SDG":SDG,"X":X,"Y":Y,"Z":Z}[op] if j==w[0] else I)
        v=m@v
    return v
def check(r,y):
    assert r["admitted"],r
    assert abs(r["estimate"]-y)<1e-10
    assert r["lower"]-2e-13<=y<=r["upper"]+2e-13
def test_independent_dense_all_native_gate_families():
    for seed in range(12):
        rng=random.Random(381800+seed);n=4;g=[]
        for op in ("H","S","SDG","X","Y","Z","CX","CNOT","CZ","SWAP","RX","RY","RZ","T","TDG","R"):
            q=rng.randrange(n)
            if op in ("CX","CNOT","CZ","SWAP"):g.append((op,*rng.sample(range(n),2)))
            elif op in ("RX","RY","RZ"):g.append((op,q,rng.uniform(-2,2)))
            elif op=="R":g.append((op,rng.randrange(1<<n),rng.randrange(1<<n),PhaseAngle.pi(seed-6,7)))
            else:g.append((op,q))
        rng.shuffle(g);basis=rng.randrange(1<<n);v=dense(n,g,basis)
        for j in range(8):
            x,z=(rng.randrange(1<<n) for _ in range(2));y=float(np.vdot(v,pauli(n,x,z)@v).real)
            for f in (expectation_flow,expectation_flow_refined,expectation_flow_portfolio):check(f(n,g,(x,z),basis=basis),y)

def test_rolling_chart_independent_dense_branch_and_phase():
    n=5;g=[("RY",j,.73) for j in range(n)]
    for i in range(2):
        g.extend(("CX",j,j+1) for j in range(n-1))
        g.extend(("R",1<<j|1<<(j+1),1<<j,.37*(i+1)) for j in range(n-1))
        g.extend(("SDG",j) for j in range(n))
    obs=(17,21);basis=9;v=dense(n,g,basis);y=float(np.vdot(v,pauli(n,*obs)@v).real)
    for limit in (1,2):
        m,tr,rows,br=_trace_rolling(n,g,obs,basis,limit)
        r=_recipes(m,tr,rows,"local",4);p=_fast_plan(r.scopes,1<<16,1<<19,12_000_000)
        assert _verify_plan(r.scopes,p)
        actual,imag,e=_contract(_tables(r),p)
        assert abs(actual-y)<1e-10 and abs(imag)<=e
        assert m>=br

def test_chart_rank_and_tamper():
    rows=(0b110,0b1101,0b10000)
    for high in (True,False):
        r,free=_chart(4,rows,high)
        assert verify_chart(4,rows,r,free)
        tamper=dict(r);tamper[1]^=1
        assert not verify_chart(4,rows,tamper,free)
    assert _chart(2,(0b110,0b111)) is None

def test_plan_independent_replay_and_caps():
    scopes=((1,2),(2,3),(3,4),(1,4),(2,))
    a=_build_plan(scopes,256,512,10000);b=_fast_plan(scopes,256,512,10000)
    assert a.certificate==b.certificate
    assert _verify_plan(scopes,b)
    bad=replace(b,operations=b.operations[1:])
    assert not _verify_plan(scopes,bad)
    g=[("RY",0,.49),("RX",1,.77),("CX",0,1),("RX",0,.63),("RY",1,.82)]
    r=expectation_flow_portfolio(2,g,(3,3),max_table_entries=2,max_live_entries=2,max_work=1)
    assert not r["admitted"] and r["reason"]=="separator cap"

def test_bounded_entrypoint_and_exact_observable_not_state():
    r=observables_flow(1,[("RY",0,.3)],[(1,0),(0,1)])
    assert r["admitted"] and r["selected_route"]=="certified_native_pauli_flow"
    check(r["results"][0],np.sin(.3));check(r["results"][1],np.cos(.3))
    with pytest.raises(ValueError):observables_flow(1,[],[])
    with pytest.raises(ValueError):expectation_flow_portfolio(2,[("invalid",0)],(1,0))
    with pytest.raises(ValueError):expectation_flow_portfolio(2,[],(4,0))
