import random
import pytest
from axiom_gtc.certified_sliced_network import certified_sliced_expectation
from axiom_gtc.continuous_heisenberg import PhaseAngle as A

def check(n,p,obs,basis=0,cap=512):
    pytest.importorskip('cotengra');pytest.importorskip('qiskit')
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector,Pauli
    from axiom_gtc.native_pauli_emission import native_pauli_rows
    q=QuantumCircuit(n)
    for i in range(n):
        if basis>>i&1:q.x(i)
    for op,*w in native_pauli_rows(n,p):
        if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
        else:getattr(q,op.lower())(*w)
    x,z=obs;label=''.join('IXZY'[((x>>i)&1)+2*((z>>i)&1)] for i in reversed(range(n)))
    ref=float(Statevector.from_instruction(q).expectation_value(Pauli(label)).real)
    v=certified_sliced_expectation(n,p,obs,basis=basis,coefficient_cap=cap,max_flops=2_000_000)
    assert v['admitted'],v
    assert v['lower']-1e-12<=ref<=v['upper']+1e-12
    assert v['peak_coefficient_slots']<=cap
    assert v['diameter']<1e-6
    return v

def test_bell_signed_noncommuting():
    for obs in [(3,0),(3,3),(0,3),(1,0)]:check(2,[('H',0),('CX',0,1)],obs)

def test_random_small_native_random_basis():
    r=random.Random(93802)
    for n in (2,3,4):
        for _ in range(4):
            p=[]
            for j in range(8):
                if j%3==0:
                    i,k=r.sample(range(n),2);p.append(('CX',i,k))
                elif j%3==1:p.append(('H',r.randrange(n)))
                else:p.append(('R',r.randrange(1<<n),r.randrange(1<<n),A.pi(r.randrange(1,8),8)))
            check(n,p,(r.randrange(1<<n),r.randrange(1<<n)),r.randrange(1<<n))

def test_refuse_tiny_cap_and_work():
    pytest.importorskip('cotengra')
    p=[('H',0),('CX',0,1),('R',3,1,A.pi(1,4))]
    assert not certified_sliced_expectation(2,p,(3,0),coefficient_cap=2,max_flops=3)['admitted']
