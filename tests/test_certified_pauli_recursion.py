from random import Random
import pytest
from axiom_gtc.certified_pauli_recursion import certified_recursive_expectation,pareto_receipts
from axiom_gtc.continuous_heisenberg import PhaseAngle as A


def test_exact_clifford_signed_and_basis():
    for basis in range(4):
        for x,z in [(0,0),(0,1),(0,2),(0,3)]:
            v=certified_recursive_expectation(2,[('X',1),('SWAP',0,1)],(x,z),basis=basis)
            out=basis^2;out=((out&1)<<1)|(out>>1)
            want=-1 if (out&z).bit_count()&1 else 1
            assert v['lower']==v['upper']==want
    assert certified_recursive_expectation(1,[('R',1,0,A.pi(1))],(0,1))['lower']==-1
    assert certified_recursive_expectation(1,[('H',0)],(1,0))['lower']==1


def test_fresh_independent_statevector():
    pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector,Pauli
    from axiom_gtc.native_pauli_emission import native_pauli_rows
    rng=Random(702701)
    for n in (2,3,4,5):
        for j in range(10):
            p=[]
            for _ in range(6):
                a,b=rng.sample(range(n),2)
                p.extend([('H',a),('CX',a,b),('S',b)])
                p.append(('R',rng.randrange(1<<n),rng.randrange(1<<n),A.pi(rng.randrange(-7,8),8)))
            x,z,basis=[rng.randrange(1<<n) for _ in range(3)]
            q=QuantumCircuit(n)
            for op,*w in native_pauli_rows(n,p):
                if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
                else:getattr(q,op.lower())(*w)
            label=''.join('IXZY'[((x>>i)&1)+2*((z>>i)&1)] for i in reversed(range(n)))
            ref=float(Statevector.from_int(basis,2**n).evolve(q).expectation_value(Pauli(label)).real)
            v=certified_recursive_expectation(n,p,(x,z),basis=basis)
            assert v['admitted'] and v['lower']-1e-12<=ref<=v['upper']+1e-12
            assert v['peak_coefficient_slots']<=512
            assert v['estimated_flops']<=10000000


def test_refusal_and_receipt_front():
    p=[('R',3,1,A.pi(1,4)),('R',2,3,A.pi(3,8))]
    assert not certified_recursive_expectation(2,p,(0,3),coefficient_cap=2)['admitted']
    assert not certified_recursive_expectation(2,p,(0,3),max_flops=1)['admitted']
    with pytest.raises(ValueError):certified_recursive_expectation(2,p,(0,3),basis=4)
    a=dict(admitted=True,diameter=1e-8,elapsed=2,peak_slots=40,estimated_flops=100)
    b=dict(a,elapsed=1)
    c=dict(a,elapsed=.1,peak_slots=64)
    d=dict(a,elapsed=.01,admitted=False)
    assert pareto_receipts(dict(a=a,b=b,c=c,d=d))==('b','c')
