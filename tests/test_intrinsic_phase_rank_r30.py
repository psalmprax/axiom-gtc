import random
import pytest
from axiom_gtc.intrinsic_phase_rank import intrinsic_phase_synthesis,fast_phase_certificate,phase_moments,_coefficients,_basis,Coordinates,_odd_tensor
from axiom_gtc.modular_phase_geometry import exact_minimum_t,phase_congruence
from axiom_gtc.affine_phase_network import phase_signature,AffinePhase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A


def _phase(n,c):return tuple(('R',0,m,A.pi(k,4)) for m,k in c.items() if k)

def _hide(basis,seed,rounds):
    rng=random.Random(seed);d={m:1 if rng.randrange(2) else 7 for m in basis}
    for _ in range(rounds):
        # Random independent combinations of 4 basis directions, not only
        # disjoint coordinate blocks; add the zero mod-8 phase identity.
        indices=rng.sample(range(len(basis)),4);s=[0]
        for i in indices:s += [v^basis[i] for v in s]
        for m in s[1:]:d[m]=(d.get(m,0)+rng.choice((1,1)))%8
    return {m:k for m,k in d.items() if k}


def _random_basis(n,r,seed):
    rng=random.Random(seed);a=[]
    while len(a)<r:
        v=rng.getrandbits(n)
        if v and len(_basis(a+[v]))>len(a):a.append(v)
    return a


def _independent_unitary(n,p,q):
    pytest.importorskip('qiskit');import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    from axiom_gtc.native_pauli_emission import native_pauli_rows
    def to_q(p):
        q=QuantumCircuit(n)
        for op,*w in native_pauli_rows(n,p):
            if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
            else:getattr(q,op.lower())(*w)
        return Operator(q).data
    a,b=to_q(p),to_q(q);phase=np.vdot(a,b)/len(a);assert np.max(np.abs(b-phase*a))<1e-10


def test_fast_certificate_matches_independent_old_and_truth_table():
    rr=random.Random(92127)
    for n in range(1,7):
        for _ in range(30):
            p={i:rr.randrange(8) for i in range(1,1<<n)};q=dict(p)
            if n>=4:
                for i in range(1,16):q[i]=(q[i]+1)%8
            if rr.randrange(2):q[1]=(q[1]+1)%8
            a=phase_signature(n,_phase(n,p));b=phase_signature(n,_phase(n,q))
            concrete=all(sum(k*((m&x).bit_count()&1) for m,k in p.items())%8==sum(k*((m&x).bit_count()&1) for m,k in q.items())%8 for x in range(1<<n))
            assert (fast_phase_certificate(a)==fast_phase_certificate(b))==concrete
            assert (phase_congruence(a)==phase_congruence(b))==concrete


def test_rank_tight_dense_hidden_direction_recovery():
    for n,r in ((8,4),(12,8),(32,12),(64,24),(128,32)):
        basis=_random_basis(n,r,9231+n);p=_phase(n,_hide(basis,932+n,4*r));p+=tuple(('CX',i,i+1) for i in range(0,n-1,5))+ (('X',0),)
        a=intrinsic_phase_synthesis(n,p);assert a['admitted'] and a['method']=='rank_tight' and a['optimal_t']==r and a['rank_lower_bound']==r
        assert set(a['physical_support'])==set(basis)
        for v in a['options'].values():assert fast_phase_certificate(phase_signature(n,v))==fast_phase_certificate(phase_signature(n,p))
        if n<=8:
            for v in a['options'].values():_independent_unitary(n,p,v)


def test_rank_compression_matches_small_exact_solver():
    rr=random.Random(92731)
    for r in (3,4,5):
        for _ in range(8):
            d={m:rr.randrange(8) for m in range(1,1<<r)};ref=exact_minimum_t(phase_signature(r,_phase(r,d)),state_cap=1<<22)
            basis=_random_basis(12,r,rr.randrange(100000));coord=Coordinates(basis);p=_phase(12,{coord.lift(m):k for m,k in d.items()});p+= (('R',0,1,A.pi(1,2)),('CZ',0,11),('X',2),('CX',0,11))
            a=intrinsic_phase_synthesis(12,p);assert a['admitted'];assert a['optimal_t']==ref['optimal_t']
            for q in a['options'].values():assert fast_phase_certificate(phase_signature(12,p))==fast_phase_certificate(phase_signature(12,q))


def test_intrinsic_rank_refusal_not_fake_lower_bound():
    # Full rank non-rank-tight on >6 coordinates, Q singular: no exact claim.
    n=8;odd=[1<<i for i in range(n)]+[(1<<0)|(1<<1),(1<<2)|(1<<3)]
    p=tuple(('R',0,m,A.pi(1,4)) for m in odd);r=intrinsic_phase_synthesis(n,p)
    assert not r['admitted'] and r['optimal_t'] is None and r['rank_lower_bound']==n
    with pytest.raises(ValueError):intrinsic_phase_synthesis(2,(('R',0,3,A.radians(.123)),))


def test_clifford_residual_rank_zero():
    p=(('R',0,7,A.pi(1,2)),('R',0,3,A.pi(1,2)),('X',0),('CZ',1,2))
    r=intrinsic_phase_synthesis(3,p);assert r['admitted'] and r['optimal_t']==0
    for a in r['options'].values():_independent_unitary(3,p,a)


def test_tamper_detection_even_residual_and_terminal():
    p=(('R',0,3,A.pi(1,4)),('R',0,6,A.pi(1,2)),('CX',0,1),('X',2));a=intrinsic_phase_synthesis(3,p);q=a['options']['chart'];s=fast_phase_certificate(phase_signature(3,q))
    assert s==fast_phase_certificate(phase_signature(3,p))
    assert s!=fast_phase_certificate(phase_signature(3,q+(('S',0),)))
    assert s!=fast_phase_certificate(phase_signature(3,q+(('CX',0,2),)))


def test_hybrid_residual_and_hidden_symplectic_phase():
    from axiom_gtc.intrinsic_phase_rank import intrinsic_hybrid_synthesis,hybrid_fast_certificate
    from axiom_gtc.intrinsic_symplectic_r30 import intrinsic_symplectic_candidates
    from axiom_gtc.exact_frame_simulator import Pauli
    from axiom_gtc.rolling_pauli_frame import _apply
    from fractions import Fraction
    n=4;basis=_random_basis(n,4,392);p=_phase(n,_hide(basis,51,3));p+=(('R',0,7,A(Fraction(3,17),Fraction(1,7))),('R',0,5,A.pi(1,8)),('CX',0,3))
    r=intrinsic_hybrid_synthesis(n,p);assert r['admitted'] and r['residual_rotations']==2
    for q in r['options'].values():assert hybrid_fast_certificate(phase_signature(n,p))==hybrid_fast_certificate(phase_signature(n,q));_independent_unitary(n,p,q)
    cliff=(('H',0),('CX',0,1),('H',2),('CX',2,3),('S',0));p=[]
    for m,k in _hide(basis,104,4).items():
        a=_apply(Pauli(0,m),cliff);sign=-1 if (a.p-(a.x&a.z).bit_count())&3==2 else 1;p.append(('R',a.x,a.z,A.pi(sign*k,4)))
    p=tuple(p)+cliff;routes=intrinsic_symplectic_candidates(n,p,windows=(0,))
    assert any(v['certificates'] for v in routes.values())
    for v in routes.values():_independent_unitary(n,p,v['program'])


def test_rank_plus_one_hidden_circuit():
    n,r=24,10;basis=_random_basis(n,r,45123);d=_hide(basis,87123,2*r)
    v=basis[0]^basis[1]^basis[2];d[v]=(d.get(v,0)+1)%8
    p=_phase(n,d);a=intrinsic_phase_synthesis(n,p,peel_cap=128)
    assert a['admitted'] and a['method']=='rank_plus_one' and a['rank_lower_bound']==r and a['proved_lower_bound']==r+1 and a['optimal_t']==r+1
    for q in a['options'].values():assert fast_phase_certificate(phase_signature(n,p))==fast_phase_certificate(phase_signature(n,q))


def test_public_r30_api_and_rank_cap():
    from axiom_gtc import full_unitary_r30_candidates
    n=16;basis=_random_basis(n,8,9291);p=_phase(n,_hide(basis,179,9))
    out=full_unitary_r30_candidates(n,p,include_r29=False)
    assert out['original']['program']==p
    assert any(v.get('certificate',{}).get('optimal_t')==8 for v in out.values())
    r=intrinsic_phase_synthesis(n,p,rank_cap=1,peel_cap=0)
    if not r['admitted']:assert r['optimal_t'] is None


def test_quadratic_factor_residual_verified_and_sparse_advantage():
    # S on a dense parity looks like a complete quadratic graph. Moment
    # factor synthesis should recover a single even parity directly.
    n=64;p=(('R',0,(1<<n)-1,A.pi(1,2)),);r=intrinsic_phase_synthesis(n,p)
    assert r['admitted'] and r['optimal_t']==0 and r['physical_quadratic_rank']==1 and r['physical_even_parities']==1
    assert len(r['options']['quadratic_direct'])==2*(n-1)+1
    assert len(r['options']['chart'])>n*n//3
    for v in r['options'].values():assert fast_phase_certificate(phase_signature(n,v))==fast_phase_certificate(phase_signature(n,p))


def test_stream_phase_parser_matches_old_and_large_bound():
    from axiom_gtc.intrinsic_phase_rank import stream_phase_signature
    rr=random.Random(74119);n=5
    for _ in range(50):
        p=[]
        for j in range(40):
            op=rr.choice(('R','CX','CZ','SWAP','X','S','SDG','Z'))
            if op=='R':p.append((op,0,rr.randrange(1<<n),A.pi(rr.randrange(1,9),8)))
            elif op in ('CX','CZ','SWAP'):p.append((op,*rr.sample(range(n),2)))
            else:p.append((op,rr.randrange(n)))
        assert stream_phase_signature(n,p)==phase_signature(n,p)
    big=(('CX',0,1),('CX',0,1))*50001
    assert stream_phase_signature(2,big)==phase_signature(2,())
    with pytest.raises(ValueError):stream_phase_signature(2,big,gate_cap=1000)
    with pytest.raises(ValueError):stream_phase_signature(2,(('CX',1,1),))


def test_blocked_linear_chart_relative_map():
    from axiom_gtc.blocked_linear_chart_r30 import blocked_linear_chart,linear_chart_candidates
    rr=random.Random(92173)
    for n in (4,8,16,32,64):
        a=[1<<i for i in range(n)];b=a.copy()
        for _ in range(n*8):
            i,j=rr.sample(range(n),2);a[j]^=a[i]
            i,j=rr.sample(range(n),2);b[j]^=b[i]
        opts=linear_chart_candidates(a,b)
        for path in opts.values():
            c=a.copy()
            for i,j in path:c[j]^=c[i]
            assert c==b
        v=blocked_linear_chart(a,b);assert v['cx']<=v['scalar_cx']


def test_exact_rank_three_obstruction_extension():
    n=8;odd=[1<<i for i in range(n)]+[3,12,48];p=tuple(('R',0,m,A.pi(1,4)) for m in odd);r=intrinsic_phase_synthesis(n,p,peel_cap=255,pair_cap=32640)
    assert r['admitted'] and r['method']=='obstruction_bound' and r['rank_lower_bound']==8 and r['optimal_t']==11
    assert r['peel_exhausted'] and r['pair_exhausted'] and r['pair_attempts']==255*254//2
    for v in r['options'].values():assert fast_phase_certificate(phase_signature(n,p))==fast_phase_certificate(phase_signature(n,v))
