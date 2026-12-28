import random
from fractions import Fraction
import pytest
from axiom_gtc.affine_phase_network import phase_signature,synthesize_affine_phase,affine_phase_candidates
from axiom_gtc.continuous_heisenberg import PhaseAngle as A


def test_exact_phase_cube():
    # All seven nonzero linear parities; shortest walk within CX-only chart graph.
    p=tuple(('R',0,m,A.pi(1,8)) for m in range(1,8))
    r=synthesize_affine_phase(3,p)
    assert r['optimal_cx']==6
    assert phase_signature(3,r['options']['exact'])==phase_signature(3,p)


def test_signed_affine_and_terminal():
    p=(('X',0),('CX',0,1),('R',0,3,A.pi(1,3)),('S',1),('SWAP',1,2),('CZ',0,2),('SDG',2))
    r=synthesize_affine_phase(3,p)
    assert r['optimal_cx'] is not None
    assert all(phase_signature(3,v)==r['signature'] for v in r['options'].values())
    assert r['signature'].shift!=0
    assert phase_signature(3,p[:-1])!=r['signature']


def test_random_and_matrix_reference():
    np=pytest.importorskip('numpy');pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    def to_qiskit(n,p):
        q=QuantumCircuit(n)
        for op,*w in p:
            if op=='R':
                mask=w[1];bits=[i for i in range(n) if mask>>i&1]
                if not bits:continue
                for i in bits[:-1]:q.cx(i,bits[-1])
                q.rz(w[2].as_float() if isinstance(w[2],A) else w[2],bits[-1])
                for i in reversed(bits[:-1]):q.cx(i,bits[-1])
            else:getattr(q,op.lower())(*w)
        return Operator(q).data
    rng=random.Random(921823);checked=0
    for n in range(2,6):
        for _ in range(30):
            p=[]
            for k in range(15):
                op=rng.choice(('X','S','SDG','CZ','CX','SWAP','R','R'))
                if op=='R':p.append((op,0,rng.randrange(1,1<<n),A(Fraction(rng.randrange(-5,6),17),Fraction(rng.randrange(-5,6),8))))
                elif op in ('CX','CZ','SWAP'):p.append((op,*rng.sample(range(n),2)))
                else:p.append((op,rng.randrange(n)))
            a=to_qiskit(n,p);r=synthesize_affine_phase(n,p,exact_cap=2500)
            for v in r['options'].values():
                b=to_qiskit(n,v);overlap=np.vdot(a,b)/len(a)
                assert np.max(np.abs(b-overlap*a))<1e-10
                checked+=1
    assert checked>=840


def test_large_sparse_active_and_caps():
    p=(('CX',12,63),('R',0,1<<63,A.pi(1,5)),('CX',12,63),('X',32))
    r=synthesize_affine_phase(64,p,exact_cap=1)
    assert r['optimal_cx'] is None
    assert all(phase_signature(64,v)==r['signature'] for v in r['options'].values())
    assert phase_signature(64,p)!=phase_signature(64,p[:-1])
    with pytest.raises(ValueError):phase_signature(4,(('R',1,0,A.pi(1,4)),))
    with pytest.raises(ValueError):synthesize_affine_phase(4,(),exact_cap=-1)


def test_window_compiler_preserves_nonmonomial_boundary():
    p=(('CX',0,1),('R',0,2,A.pi(1,4)),('CX',0,1),('H',1),('CX',1,0),('R',0,1,A.pi(1,4)),('CX',1,0))
    for route in affine_phase_candidates(2,p).values():
        q=route['program'];j=q.index(('H',1))
        assert phase_signature(2,q[:j])==phase_signature(2,p[:3]);assert phase_signature(2,q[j+1:])==phase_signature(2,p[4:])


def test_dirty_wide_fanout_fanin():
    from axiom_gtc.parallel_affine_stars import parallel_stars
    from axiom_gtc.clifford_reconciliation import signed_tableau
    from axiom_gtc.rolling_pauli_frame import _depth
    for n in (8,16,32,64,128):
        for flip in (False,True):
            p=tuple(('CX',i,0) if flip else ('CX',0,i) for i in range(1,n))
            r=parallel_stars(n,p);q=r['program']
            assert signed_tableau(n,p)==signed_tableau(n,q)
            assert _depth(q)<_depth(p)
            assert len(q)<=3*len(p)


def test_commutation_frontier_independent_full_unitary():
    pytest.importorskip('qiskit');np=pytest.importorskip('numpy')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    from axiom_gtc.commutation_frontier import frontier_candidates
    from axiom_gtc.native_pauli_emission import native_pauli_rows
    rng=random.Random(231222)
    def matrix(n,p):
        q=QuantumCircuit(n)
        for op,*w in native_pauli_rows(n,p):
            if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
            else:getattr(q,op.lower())(*w)
        return Operator(q).data
    inversions=0
    for _ in range(20):
        n=4;p=[]
        for j in range(28):
            op=rng.choice(('H','S','CX','CZ','SWAP','R','R','X'))
            if op=='R':p.append((op,rng.randrange(1<<n),rng.randrange(1<<n),A.pi(rng.randrange(1,8),8)))
            elif op in ('CX','CZ','SWAP'):p.append((op,*rng.sample(range(n),2)))
            else:p.append((op,rng.randrange(n)))
        a=matrix(n,p)
        for row in frontier_candidates(n,p).values():
            b=matrix(n,row['program']);aligned=np.vdot(a,b)/len(a)
            assert np.max(np.abs(b-aligned*a))<1e-10
            inversions+=row['order']['commuting_inversions']
    assert inversions>0


def test_factorized_wide_phase_network():
    from axiom_gtc.pauli_subspace_compiler import resource_proxy
    p=tuple(('R',0,m<<(3*j),A.pi(1,8)) for j in range(16) for m in range(1,8))
    r=synthesize_affine_phase(64,p,exact_cap=100_000)
    assert phase_signature(64,r['options']['factor_cx'])==r['signature']
    assert resource_proxy(r['options']['factor_cx'])[0]<=96
    assert resource_proxy(p)[0]==160


def test_multiaxis_commuting_geometry():
    pytest.importorskip('qiskit');np=pytest.importorskip('numpy')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    from axiom_gtc.commuting_geometry import commuting_geometry_candidates,diagonalize_commuting
    from axiom_gtc.native_pauli_emission import native_pauli_rows
    from axiom_gtc.exact_frame_simulator import Pauli
    from axiom_gtc.rolling_pauli_frame import _apply
    rng=random.Random(921113)
    def matrix(n,p):
        q=QuantumCircuit(n)
        for op,*w in native_pauli_rows(n,p):
            if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
            else:getattr(q,op.lower())(*w)
        return Operator(q).data
    with pytest.raises(ValueError):diagonalize_commuting(2,(Pauli(1,0),Pauli(0,1)))
    for _ in range(12):
        n=4;cliff=[('CX',*rng.sample(range(n),2)) if j%2==0 else ('H',rng.randrange(n)) for j in range(8)]
        axes=[_apply(Pauli(0,m),cliff) for m in range(1,1<<n)]
        chart,images=diagonalize_commuting(n,axes)
        assert all(not a.x for a in images)
        p=tuple(('R',a.x,a.z,A.pi(-1 if (a.p-(a.x&a.z).bit_count())&3==2 else 1,8)) for a in axes)+tuple(cliff)
        a=matrix(n,p)
        for row in commuting_geometry_candidates(n,p,windows=(12,0)).values():
            b=matrix(n,row['program']);aligned=np.vdot(a,b)/len(a)
            assert np.max(np.abs(b-aligned*a))<1e-10


def test_public_r28_portfolio_retains_original_and_wide_route():
    from axiom_gtc import full_unitary_r28_candidates
    from axiom_gtc.rolling_pauli_frame import _depth
    p=[['CX',0,i] for i in range(1,16)]
    out=full_unitary_r28_candidates(16,p,include_r26=False)
    assert out['original']['program']==tuple(tuple(r) for r in p)
    assert min(_depth(r['program']) for r in out.values())<15
    with pytest.raises(ValueError):full_unitary_r28_candidates(64,(),include_geometry=True)


def test_independent_minimum_certificate_three_wire():
    # Independent exhaustive enumeration of all smaller CX-only paths.
    # Tracks concrete basis truth tables for the three output wires, not the
    # compiler's GF(2) coordinate solver or state-graph search.
    from itertools import product
    wires=tuple(sum(((x>>i)&1)<<x for x in range(8)) for i in range(3))
    all_parities={sum(((x&m).bit_count()&1)<<x for x in range(8)) for m in range(1,8)}
    choices=tuple((a,b) for a in range(3) for b in range(3) if a!=b)
    for k in range(6):
        for path in product(choices,repeat=k):
            chart=list(wires);seen=set(chart)
            for a,b in path:chart[b]^=chart[a];seen.add(chart[b])
            assert chart!=list(wires) or not all_parities<=seen
    p=tuple(('R',0,m,A.pi(1,8)) for m in range(1,8))
    result=synthesize_affine_phase(3,p)
    assert result['optimal_cx']==6


def test_phase_sign_and_permutation_tamper_controls():
    p=(('X',0),('R',0,1,A.pi(1,4)),('CX',0,1),('R',0,2,A.pi(1,8)))
    target=phase_signature(2,p)
    assert phase_signature(2,p[1:])!=target
    assert phase_signature(2,p[:2]+p[3:])!=target
    assert phase_signature(2,p[:-1]+(('R',0,2,A.pi(-1,8)),))!=target
