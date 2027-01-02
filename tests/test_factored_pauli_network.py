from random import Random
import pytest
from axiom_gtc.certified_sliced_network import native_network, _gate_tensor
from axiom_gtc.factored_pauli_network import factored_network,certified_factored_expectation
from axiom_gtc.continuous_heisenberg import PhaseAngle as A


def test_local_rank_two_identity():
    import numpy as np
    # Compare every matrix entry to the previous dense leaf, including Y.
    # This independent check explicitly sums the two product branches.
    for x in range(4):
        for z in range(4):
            if not (x|z):continue
            a=A.pi(3,8)
            dense,err=_gate_tensor('R',(x,z,a,2))
            if not x:continue
            coeff,rad=_gate_tensor('R_BRANCH',(a,1j**((x&z).bit_count()%4)))
            for i in range(4):
                for o in range(4):
                    total=0j
                    for branch in (0,1):
                        val=coeff[branch]
                        for q in range(2):
                            bit=(i>>q)&1;out=(o>>q)&1;zq=(z>>q)&1
                            if x>>q&1:
                                tbl,_=_gate_tensor('R_XOR',(zq,));val*=tbl[out,bit,branch]
                            else:
                                val*=int(out==bit)
                                if zq:
                                    tbl,_=_gate_tensor('R_Z_PHASE',());val*=tbl[bit,branch]
                        total+=val
                    ix=tuple((o>>q)&1 for q in range(2))+tuple((i>>q)&1 for q in range(2))
                    assert abs(total-dense[ix])<=err[ix]+rad.sum()+1e-15


def test_sign_and_fixed_scalar():
    pytest.importorskip('cotengra')
    v=certified_factored_expectation(1,[('X',0)],(0,1))
    assert v['admitted'] and v['upper']<-.999999
    v=certified_factored_expectation(2,[('H',0)],(1,0))
    assert v['admitted'] and v['lower']>.999999
    v=certified_factored_expectation(2,[('H',0)],(0,1))
    assert v['admitted'] and v['estimate']==0
    assert certified_factored_expectation(2,[],(0,0))['estimate']==1


def test_dense_factorized_oracle():
    pytest.importorskip('cotengra');pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector,Pauli
    from axiom_gtc.native_pauli_emission import native_pauli_rows
    rng=Random(601027)
    for n in (2,3,4):
        for j in range(8):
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
            v=certified_factored_expectation(n,p,(x,z),basis=basis,optimizer_seed=601027)
            assert v['admitted'] and v['lower']-1e-12<=ref<=v['upper']+1e-12
            assert v['peak_coefficient_slots']<=512


def test_invalid_and_cap_refusal():
    for p in ([()], [('R',4,0,1.)], [('CX',0,0)]):
        with pytest.raises(ValueError):factored_network(2,p,(3,0))
    with pytest.raises(ValueError):factored_network(2,[],(0,1),basis=4)
    pytest.importorskip('cotengra')
    p=[('R',3,1,A.pi(1,4)),('R',2,3,A.pi(3,8))]
    assert not certified_factored_expectation(2,p,(0,3),coefficient_cap=2,max_flops=2)['admitted']
