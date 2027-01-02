from random import Random
import pytest
from axiom_gtc.certified_sliced_network import native_network, certified_sliced_expectation
from axiom_gtc.continuous_heisenberg import PhaseAngle as A


def test_reused_control_hyperedge_and_swap():
    p = [('H',0),('CX',0,1),('CX',0,2),('SWAP',0,2)]
    old=native_network(3,p,(7,0))
    new=native_network(3,p,(7,0),wire_aliases=True)
    assert len(new)==len(old)-2
    aliases=[l for l in new if l.kind=='CX_ALIAS']
    assert len(aliases)==4
    assert all(len(l.full_inds)==3 for l in aliases)
    assert aliases[0].full_inds[1]==aliases[1].full_inds[1]
    pytest.importorskip('cotengra')
    v=certified_sliced_expectation(3,p,(7,0),wire_aliases=True)
    assert v['admitted'] and v['lower']<=1<=v['upper']
    # Asymmetric fixed input exposes output-label mistakes under rewiring.
    assert certified_sliced_expectation(2,[('SWAP',0,1)],(0,2),basis=1,wire_aliases=True)['upper'] < -.999999
    assert certified_sliced_expectation(2,[('SWAP',0,1)],(2,0),basis=1,wire_aliases=True)['estimate']==0


def test_alias_random_statevector_oracle():
    pytest.importorskip('cotengra')
    pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector,Pauli
    rng=Random(7020102)
    for n in (2,3,4):
        for j in range(8):
            p=[];q=QuantumCircuit(n)
            for i in range(8):
                a,b=rng.sample(range(n),2)
                if i%4==0:p.append(('SWAP',a,b));q.swap(a,b)
                elif i%4==1:p.append(('H',a));q.h(a)
                elif i%4==2:p.append(('CX',a,b));q.cx(a,b)
                else:
                    t=A.pi(rng.randrange(1,8),8)
                    p.append(('R',1<<a,1<<a,t));q.ry(t.as_float(),a)
            x,z,basis=[rng.randrange(1<<n) for _ in range(3)]
            label=''.join('IXZY'[((x>>i)&1)+2*((z>>i)&1)] for i in reversed(range(n)))
            ref=float(Statevector.from_int(basis,2**n).evolve(q).expectation_value(Pauli(label)).real)
            for alias in (False,True):
                v=certified_sliced_expectation(n,p,(x,z),basis=basis,wire_aliases=alias)
                assert v['admitted']
                assert v['lower']-1e-12<=ref<=v['upper']+1e-12
    assert not certified_sliced_expectation(2,[('H',0),('CX',0,1)],(3,0),wire_aliases=True,coefficient_cap=2,max_flops=2)['admitted']
