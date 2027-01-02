from random import Random
import pytest
from axiom_gtc.certified_prefix_separator import certified_separator_expectation
from axiom_gtc.continuous_heisenberg import PhaseAngle as A


def test_product_prefix_known_sign():
    p=[('R',1,0,A.pi(1)),('R',0,2,A.pi(1,3))]
    v=certified_separator_expectation(2,p,(0,3))
    assert v['admitted'] and v['lower']==v['upper']==-1
    assert v['prefix_rotations']>=1
    assert v['peak_coefficient_slots']<=512


def test_local_pair_table_and_dense_suffix_oracle():
    pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector,Pauli
    from axiom_gtc.native_pauli_emission import native_pauli_rows
    rng=Random(27010412)
    cases=0
    for n in (3,4,5,6):
        for j in range(10):
            # Force distinct noncommuting local components and an entangled suffix.
            p=[]
            for q in range(n):
                p.extend([('R',1<<q,1<<q,A.pi(rng.randrange(1,8),8)),
                          ('R',0,1<<q,A.pi(rng.randrange(1,8),8))])
            for q in range(0,n-1,2):
                mask=3<<q
                p.extend([('R',mask,0,A.pi(1,5)),('R',mask,mask,A.pi(2,7))])
            for _ in range(4):
                p.append(('R',rng.randrange(1<<n),rng.randrange(1<<n),A.pi(rng.randrange(-7,8),8)))
            x,z,basis=[rng.randrange(1<<n) for _ in range(3)]
            if not (x|z):x=1
            q=QuantumCircuit(n)
            for op,*w in native_pauli_rows(n,p):
                if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
                else:getattr(q,op.lower())(*w)
            label=''.join('IXZY'[((x>>i)&1)+2*((z>>i)&1)] for i in reversed(range(n)))
            ref=float(Statevector.from_int(basis,2**n).evolve(q).expectation_value(Pauli(label)).real)
            v=certified_separator_expectation(n,p,(x,z),basis=basis)
            assert v['admitted'] and v['lower']-1e-12<=ref<=v['upper']+1e-12,(n,j,v,ref)
            assert v['peak_coefficient_slots']<=512 and v['estimated_flops']<=10000000
            assert v['table_slots']<=v['peak_coefficient_slots']
            cases+=1
    assert cases==40


def test_budget_and_invalid_refusal():
    p=[('R',1,0,A.pi(1,4)),('R',3,1,A.pi(3,8))]
    assert not certified_separator_expectation(2,p,(0,3),coefficient_cap=2)['admitted']
    assert not certified_separator_expectation(2,p,(0,3),max_flops=1)['admitted']
    with pytest.raises(ValueError):certified_separator_expectation(2,p,(0,3),basis=4)
    # No bounded component cut if first effective rotation spans 4+ wires.
    assert not certified_separator_expectation(4,[('R',15,0,A.pi(1,8))],(0,1))['admitted']
