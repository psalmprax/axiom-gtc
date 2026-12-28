import random
from fractions import Fraction
import pytest
from axiom_gtc.topological_affine import Coupling,remote_cx,parity_tree,route_local,topological_candidates,topology_phase_options
from axiom_gtc.modular_phase_geometry import phase_congruence,exact_minimum_t,modular_phase_options,modular_phase_candidates
from axiom_gtc.affine_phase_network import phase_signature
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.clifford_reconciliation import signed_tableau
from axiom_gtc.native_pauli_emission import native_pauli_rows


def matrix(n,p):
    pytest.importorskip('qiskit');from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    q=QuantumCircuit(n)
    for op,*w in native_pauli_rows(n,p):
        if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
        else:getattr(q,op.lower())(*w)
    return Operator(q).data

def verify(n,a,b):
    import numpy as np
    x=matrix(n,a);y=matrix(n,b);phase=np.vdot(x,y)/len(x);assert np.max(np.abs(y-phase*x))<1e-10


def test_remote_cx_dirty_wire_exact():
    for n in range(2,17):
        g=Coupling(n,[(i,i+1) for i in range(n-1)])
        for a,b in ((0,n-1),(n-1,0),(0,1)):
            p=remote_cx(g,a,b);assert signed_tableau(n,p)==signed_tableau(n,(('CX',a,b),));g.check(p)
            assert len(p)==(1 if abs(a-b)==1 else 4*abs(a-b)-4)


def test_steiner_tree_arbitrary_dirty_parity():
    rr=random.Random(92173)
    for n in (4,8,16,64):
        edges=[(i,i+1) for i in range(n-1)]+[(i,i+3) for i in range(n-3) if i%2==0]
        g=Coupling(n,edges,{tuple(sorted(e)):rr.randrange(1,8) for e in edges})
        for j in range(40):
            mask=rr.getrandbits(n) or 1;root=next(i for i in range(n) if mask>>i&1)
            p=parity_tree(g,mask,root,weighted=bool(j%2));g.check(p)
            # Independent signed generator proof of RZ transport.
            from axiom_gtc.rolling_pauli_frame import _apply,_undo
            from axiom_gtc.exact_frame_simulator import Pauli
            assert _apply(Pauli(0,1<<root),_undo(p))==Pauli(0,mask)


def test_random_topology_full_unitaries():
    r=random.Random(87432);n=4;edges=[(0,1),(1,2),(2,3)];g=Coupling(n,edges)
    for _ in range(24):
        p=[]
        for j in range(14):
            op=r.choice(('CX','CZ','SWAP','H','X','R','R'))
            if op in ('CX','CZ','SWAP'):p.append((op,*r.sample(range(n),2)))
            elif op=='R':p.append((op,r.randrange(1<<n),r.randrange(1<<n),A.pi(r.randrange(1,8),8)))
            else:p.append((op,r.randrange(n)))
        for row in topological_candidates(n,p,edges,exact_cap=1800).values():g.check(row['program']);verify(n,p,row['program'])
        verify(n,p,route_local(g,p))


def test_native_minimum_small_path():
    p=(('R',0,5,A.pi(1,4)),);g=Coupling(3,[(0,1),(1,2)]);r=topology_phase_options(g,p,exact_cap=20000)
    assert r['optimal_cx']==6
    assert phase_signature(3,p)==phase_signature(3,r['options']['exact'])
    assert topology_phase_options(g,p,exact_cap=1)['optimal_cx'] is None


def test_modular_phase_identity_independent_dense_and_tamper():
    for n,k in [(2,4),(3,2),(4,1)]:
        p=tuple(('R',0,m,A.pi(k,4)) for m in range(1,1<<n));r=modular_phase_options(n,p)
        assert any(not row['program'] for row in r.values())
        verify(n,p,())
        assert phase_congruence(phase_signature(n,p))!=phase_congruence(phase_signature(n,p[:-1]))
    # Exact residual and modular identity can share a parity.
    p=tuple(('R',0,m,A.pi(1,4)) for m in range(1,16))+(('R',0,5,A(Fraction(3,17),Fraction(1,7))),)
    r=modular_phase_options(4,p);assert r
    for row in r.values():verify(4,p,row['program'])


def test_exact_t_minimum_independent_coset_enumeration():
    n=4;r=random.Random(98721);p=tuple(('R',0,m,A.pi(r.randrange(8),4)) for m in range(1,16));sig=phase_signature(n,p);opt=exact_minimum_t(sig)
    # Independent parity syndrome: use parity on all monomial constraints
    # via direct enumeration of 2^15 candidate odd supports.
    odd=sum(1<<(m-1) for m,a in sig.phases if int(4*a.p)&1)
    terms=[m for m in range(1,16) if m.bit_count()<=3];checks=[sum(1<<(m-1) for m in range(1,16) if m&t==t) for t in terms]
    target=tuple((odd&c).bit_count()&1 for c in checks)
    minimum=min(v.bit_count() for v in range(1<<15) if tuple((v&c).bit_count()&1 for c in checks)==target)
    assert opt['optimal_t']==minimum
    q=tuple(('R',0,m,a) for m,a in opt['signature'].phases);verify(n,p,q)


def test_random_modular_phase_with_clifford_terminal():
    r=random.Random(52318)
    for n in (3,4,5):
        for _ in range(10):
            p=tuple(('R',0,m,A.pi(r.randrange(8),4)) for m in range(1,1<<n))+(('CX',0,n-1),('X',1))
            opt=exact_minimum_t(phase_signature(n,p));assert opt['optimal_t']<=opt['original_t']
            for k,row in modular_phase_options(n,p).items():verify(n,p,row['program'])


def test_graph_validation():
    with pytest.raises(ValueError):Coupling(4,[(0,1)])
    with pytest.raises(ValueError):Coupling(2,[(0,1)],{(0,1):-1})
    with pytest.raises(ValueError):parity_tree(Coupling(2,[(0,1)]),1,1)


def test_modular_symplectic_full_unitary_hidden_identity():
    from axiom_gtc.modular_symplectic import modular_symplectic_candidates
    from axiom_gtc.exact_frame_simulator import Pauli
    from axiom_gtc.rolling_pauli_frame import _apply
    n=4;cliff=(('H',0),('CX',0,1),('H',2),('CX',2,3),('S',0))
    # A non-diagonal hidden identity in signed commuting Pauli coordinates.
    p=[]
    for m in range(1,16):
        q=_apply(Pauli(0,m),cliff);sign=-1 if ((q.p-(q.x&q.z).bit_count())&3)==2 else 1
        p.append(('R',q.x,q.z,A.pi(sign,4)))
    p=tuple(p)+cliff
    out=modular_symplectic_candidates(n,p,windows=(0,))
    assert any(r['modular_receipts'] for r in out.values())
    for row in out.values():verify(n,p,row['program'])


def test_dynamic_routing_dirty_output_permutation_and_restoration():
    from axiom_gtc.dynamic_topology_routing import dynamic_route
    import numpy as np
    rr=random.Random(92173);n=4;edges=[(0,1),(1,2),(2,3)];g=Coupling(n,edges)
    for _ in range(12):
        p=[]
        for j in range(10):
            op=rr.choice(('H','R','CX','SWAP','CZ','X'))
            if op in ('CX','CZ','SWAP'):p.append((op,*rr.sample(range(n),2)))
            elif op=='R':p.append((op,rr.randrange(1<<n),rr.randrange(1<<n),A.pi(rr.randrange(1,8),8)))
            else:p.append((op,rr.randrange(n)))
        for mode in ('cx','depth','risk'):
            r=dynamic_route(n,p,edges,mode=mode,beam_width=3);g.check(r['program']);b=matrix(n,r['program']);a=matrix(n,p)
            mapped=[sum(1<<r['final_layout'][j] for j in range(n) if x>>j&1) for x in range(1<<n)];b=b[mapped,:];phase=np.vdot(a,b)/len(a);assert np.max(np.abs(b-phase*a))<1e-10
        r=dynamic_route(n,p,edges,beam_width=3,restore_output=True);assert r['final_layout']==tuple(range(n));verify(n,p,r['program'])


def test_exact_clifford_angle_closure_and_no_rounding():
    from axiom_gtc.clifford_phase_closure import close_window,closure_candidates,_clifford_rotation
    import math
    assert _clifford_rotation(0,1,A.radians(math.pi/2)) is None
    for n in (2,3,4):
        rr=random.Random(7411+n)
        for _ in range(12):
            p=tuple(('R',rr.randrange(1<<n),rr.randrange(1<<n),A.pi(rr.randrange(1,8),4)) for i in range(20))
            r=close_window(n,p);verify(n,p,r['program'])
    p=tuple([('R',0,3,A.pi(1,4))]+[('R',0,1<<i,A.pi(1,8)) for i in range(2,42)]+[('R',0,3,A.pi(1,4))])
    r=close_window(42,p);assert r['folded']>=1 and r['promoted']>=1


def test_terminal_parity_absorption_independent_full_operator():
    from axiom_gtc.terminal_parity_readout import trim_terminal_readouts
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    import numpy as np
    rr=random.Random(14112);n=4
    def to_q(p):
        q=QuantumCircuit(n)
        for op,*w in p:
            if op=='RZ':q.rz(w[1],w[0])
            else:getattr(q,op.lower())(*w)
        return Operator(q).data
    def diag(m,s):return np.diag([s*(-1)**((j&m).bit_count()) for j in range(1<<n)])
    for _ in range(64):
        p=[]
        for i in range(35):
            op=rr.choice(('RZ','X','CX','SX'))
            if op=='CX':p.append((op,*rr.sample(range(n),2)))
            elif op=='RZ':p.append((op,rr.randrange(n),rr.uniform(-1,1)))
            else:p.append((op,rr.randrange(n)))
        obs=tuple((rr.randrange(1<<n),rr.choice((-1,1))) for _ in range(3));r=trim_terminal_readouts(n,p,obs);a,b=to_q(p),to_q(r.program)
        for m,s in zip(obs,r.parities):assert np.max(np.abs(a.conj().T@diag(*m)@a-b.conj().T@diag(*s)@b))<1e-10
    r=trim_terminal_readouts(3,(('SX',0),('RZ',0,.1),('CX',0,1),('X',1),('RZ',2,.2)),((2,1),))
    assert r.program==(('SX',0),) and r.parities==((3,-1),)


def test_wide_factor_phase_minimum_and_terminal_map():
    from axiom_gtc.modular_phase_geometry import factorized_exact_t
    for n in (16,64,128):
        p=tuple(('R',0,m<<(4*j),A.pi(1,4)) for j in range(n//4) for m in range(1,16))+tuple(('R',0,1<<(4*j),A.pi(1,4)) for j in range(n//4)) + tuple(('CX',i,i+1) for i in range(3,n-1,4))
        r=factorized_exact_t(n,p);assert r['all_factors_exact'];assert r['factor_minimum_t']==n//4
        assert phase_congruence(phase_signature(n,p))==phase_congruence(phase_signature(n,r['program']))


def test_public_r29_interfaces():
    from axiom_gtc import full_unitary_r29_candidates,topology_r29_candidates
    p=tuple(('R',0,m,A.pi(1,4)) for m in range(1,16));r=full_unitary_r29_candidates(4,p,include_r28=False)
    assert r['original']['program']==p and any(not x['program'] for x in r.values())
    g=topology_r29_candidates(3,(('CX',0,2),),[(0,1),(1,2)],beam_width=2)
    assert all(sorted(v['final_layout'])==[0,1,2] for v in g.values())
