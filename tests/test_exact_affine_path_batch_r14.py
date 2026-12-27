import random,copy
from unittest import TestCase
import numpy as np
from axiom_gtc.exact_affine_path_batch import AffinePathBatchSimulator,_expand_phase,verify_terminal_certificate
from axiom_gtc.exact_separator_tensor import SeparatorTensorSimulator,SeparatorLimit
from axiom_gtc.affine_path_portfolio import basis_query_portfolio
from axiom_gtc.affine_path_cli import run
from axiom_gtc.exact_frame_simulator import Cyclo,CZERO,CONE


def test_fresh_mixed_gate_full_exact_state_and_initials():
    rng=random.Random(14161)
    for i in range(24):
        n=3+i%3;gates=[];initial=rng.randrange(1<<n)
        for _ in range(28):
            g=rng.choice(['H','T','TDG','S','SDG','X','Y','Z','CZ','CX','CCZ','CCX','SWAP']);arity=3 if g in ('CCZ','CCX') else 2 if g in ('CZ','CX','SWAP') else 1;gates.append((g,*rng.sample(range(n),arity)))
        a=AffinePathBatchSimulator(n,gates,initial);b=SeparatorTensorSimulator(n).run([('X',q) for q in range(n) if initial>>q&1]+gates);words=list(range(1<<n));v=a.basis_amplitudes(words);w=[b.basis_amplitude(j) for j in words];assert v==w
        assert sum((x*x.conjugate() for x in v),CZERO)==CONE


def test_mod8_expansion_exhaustive():
    rng=random.Random(14184)
    for _ in range(80):
        terms=[]
        for j in range(12):
            k=rng.randrange(1,8);arity=rng.choice([1,2,3]) if k==4 else 1;ops=tuple((rng.randrange(16),rng.randrange(8),rng.randrange(2)) for _ in range(arity));terms.append((k,ops))
        exp,_=_expand_phase(terms,100000)
        def eval(ts,f,y):
            v=0
            for k,ops in ts:
                x=1
                for a,b,c in ops:x&=((a&f).bit_count()^(b&y).bit_count()^c)&1
                v+=k*x
            return v%8
        for f in range(16):
            for y in range(8):assert eval(terms,f,y)==eval(exp,f,y)


def test_cancellation_and_big_integer_exact():
    # One connected chain that has an enormous exact numerator but identity
    # output. H^2 blocks connected via conjugation with CX layers.
    n=72;g=[('H',i) for i in range(n)]+[('CX',i,i+1) for i in range(n-1)];g=g+list(reversed(g));h=AffinePathBatchSimulator(n,g)
    vals=h.basis_amplitudes([0,1,1<<71,3]);assert vals==[CONE,CZERO,CZERO,CZERO];assert h.metrics()['arbitrary_integer_separators']>0 or h.h>=128
    # Independent giant scalar from one-wire repetitions: forces bigint in final product.
    h=AffinePathBatchSimulator(1,[('H',0),('H',0)]*80);assert h.basis_amplitudes([0,1])==[CONE,CZERO];assert h.metrics()['arbitrary_integer_separators']>0


def test_mod8_dense_parity_cancellation_admits():
    # Four independent 20-wire parities; 15 terms form a zero mod8
    # identity. Dense phase scopes exceed width cap, but exact multilinear
    # cancellation leaves a nontrivial local H/T/H chain.
    n=20;r=random.Random(14924);mask=[(1<<i)|sum(1<<j for j in range(4,n) if r.random()<.7) for i in range(4)];g=[('H',i) for i in range(n)]
    for k in range(1,16):
        b=0
        for i,m in enumerate(mask):
            if k>>i&1:b^=m
        q=[i for i in range(n) if b>>i&1];f=[('CX',i,q[-1]) for i in q[:-1]];g+=f+[('T',q[-1])]+list(reversed(f))
    g += [('T',i) for i in range(n)]+[('H',i) for i in range(n)]
    h=AffinePathBatchSimulator(n,g,max_table_entries=16,max_live_entries=1024);ref=AffinePathBatchSimulator(n,[('H',i) for i in range(n)]+[('T',i) for i in range(n)]+[('H',i) for i in range(n)],max_table_entries=16,max_live_entries=1024);assert h.metrics()['phase_route']=='mod-8 multilinear';assert h.basis_amplitudes([0,1,2,3,1024,2**n-1])==ref.basis_amplitudes([0,1,2,3,1024,2**n-1])


def test_output_certificate_corruption_and_constraint():
    g=[('H',0),('H',2),('CX',0,1),('CX',2,3),('T',1),('H',0)];h=AffinePathBatchSimulator(5,g,initial=16);assert verify_terminal_certificate(h.wires,h.repl,h.constraints,h.free,5)
    assert h.basis_amplitude(0)==CZERO
    rr=list(h.repl);f,o,b=rr[0];rr[0]=(f,o,b^1);assert not verify_terminal_certificate(h.wires,rr,h.constraints,h.free,5)
    cc=list(h.constraints);x,b=cc[0];cc[0]=(x,b^1);assert not verify_terminal_certificate(h.wires,h.repl,cc,h.free,5)


def test_resource_refusal_and_temporal_fallback():
    n=12;g=[('H',i) for i in range(n)]
    for i in range(n):
        for j in range(i+1,n):g +=[('CZ',i,j)]
    g+=[('H',i) for i in range(n)]
    with TestCase().assertRaisesRegex(SeparatorLimit,'cap'):AffinePathBatchSimulator(n,g,max_table_entries=16,max_live_entries=1024)
    with TestCase().assertRaisesRegex(ValueError,'unsupported'):AffinePathBatchSimulator(3,[('RX',0)])
    a,r=basis_query_portfolio(3,[('H',0),('H',1),('CCX',0,1,2)],list(range(8)));assert r['route']=='R14-affine-path';assert a==[SeparatorTensorSimulator(3).run([('H',0),('H',1),('CCX',0,1,2)]).basis_amplitude(i) for i in range(8)]
    b,r0=basis_query_portfolio(3,[('H',0)], [0]);assert r0['route']=='R13-temporal-separator'
    result=run({'qubits':16,'circuit':[('H',0),('CX',0,1)],'indices':[0,1,3]});assert result['route']['route']=='R14-affine-path'


def test_independent_mod8_polynomial_corruption():
    from axiom_gtc.mod8_phase_certificate import verify_mod8_phase_expansion
    terms=[(1,((7,13,1),)),(4,((15,3,0),(2,5,1))),(3,((8,0,1),))];expanded,_=_expand_phase(terms,1000);ok,work=verify_mod8_phase_expansion(terms,expanded);assert ok and work>0
    bad=list(expanded);k,ops=bad[0];bad[0]=((k+1)%8,ops);assert not verify_mod8_phase_expansion(terms,bad)[0]
    assert not verify_mod8_phase_expansion(terms,expanded,work_cap=1)[0]


def test_path_and_query_caps_preflight():
    with TestCase().assertRaisesRegex(SeparatorLimit,'Hadamard path cap'):AffinePathBatchSimulator(3,[('CCX',0,1,2)],max_hadamards=1)
    with TestCase().assertRaisesRegex(SeparatorLimit,'step cap'):AffinePathBatchSimulator(2,[('H',0),('H',1)],max_steps=1)
    h=AffinePathBatchSimulator(2,[('H',0)],max_queries=1)
    with TestCase().assertRaisesRegex(ValueError,'query'):h.basis_amplitudes([0,1])
