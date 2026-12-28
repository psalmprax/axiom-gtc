import random
import pytest
from axiom_gtc.open_symplectic_frames import localize_general,open_diagonal_walk,open_frame_compile,_rank_bits
from axiom_gtc.exact_frame_simulator import Pauli
from axiom_gtc.rolling_pauli_frame import _apply,_canonical,_undo
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.native_pauli_emission import native_pauli_rows


def qmatrix(n,p):
    pytest.importorskip('qiskit');from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    q=QuantumCircuit(n)
    for op,*w in native_pauli_rows(n,p):
        if op.startswith('R') or op=='CP':getattr(q,op.lower())(w[-1].as_float() if isinstance(w[-1],A) else w[-1],*w[:-1])
        else:getattr(q,op.lower())(*w)
    return Operator(q).data

def pauli(n,p,s):
    from qiskit.quantum_info import Pauli as Q
    x,z=p;return s*Q(''.join('IXZY'[((x>>i)&1)+2*((z>>i)&1)] for i in reversed(range(n)))).to_matrix()


def test_general_rank_wide_signed_chart():
    rng=random.Random(9381)
    for n,r in ((8,12),(16,24),(64,40),(128,32)):
        axes=[(rng.getrandbits(n),rng.getrandbits(n)) for _ in range(r)]
        chart=localize_general(n,tuple(axes));assert chart['minimum_wires']==chart['rank']-chart['symplectic_rank']//2
        for (x,z),p in zip(axes,chart['images']):assert _canonical(_apply(Pauli(x,z,(x&z).bit_count()),chart['chart']))==p


def test_open_phase_identity_and_closed_unitary():
    import numpy as np
    rr=random.Random(9238)
    for n in (3,4,5):
        p=tuple(('R',0,m,A.pi(rr.randrange(1,8),8)) for m in range(1,1<<n));a=qmatrix(n,p)
        for mode in ('near','coverage','depth'):
            body,frame=open_diagonal_walk(n,p,strategy=mode);b=qmatrix(n,body+_undo(frame));phase=np.vdot(a,b)/len(a);assert np.max(np.abs(b-phase*a))<1e-10


def test_random_noncommuting_open_readout_operator():
    import numpy as np
    rr=random.Random(91387)
    for n in (3,4):
        for _ in range(12):
            rot=tuple(((rr.randrange(1<<n),rr.randrange(1<<n)),A.pi(rr.randrange(1,8),8)) for j in range(13));a=qmatrix(n,tuple(('R',*p,v) for p,v in rot));rd=(((0,1),1),((0,3),-1));r=open_frame_compile(n,rot,rd,beam_width=2,max_block=8);assert r['admitted'];b=qmatrix(n,r['program'])
            for old,new in zip(rd,r['readouts']):assert np.max(np.abs(a.conj().T@pauli(n,*old)@a-b.conj().T@pauli(n,*new)@b))<1e-10


def test_refuses_noncommuting_readouts_and_work_cap():
    with pytest.raises(ValueError):open_frame_compile(2,[((1,0),A.pi(1,4))],[((1,0),1),((0,1),1)])
    r=open_frame_compile(3,[((3,4),A.pi(1,4))]*10,[((0,1),1)],work_cap=1);assert not r['admitted']
