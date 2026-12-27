import random,copy
from unittest import TestCase
from axiom_gtc.exact_quadratic_magic import QuadraticMagicSimulator
from axiom_gtc.exact_affine_path_batch import AffinePathBatchSimulator
from axiom_gtc.exact_separator_tensor import SeparatorLimit
from axiom_gtc.exact_frame_simulator import Cyclo,CZERO,CONE
from axiom_gtc.quadratic_magic_certificate import verify_quadratic_certificate,verify_local_identities
from axiom_gtc.quadratic_magic_portfolio import basis_query_portfolio
from axiom_gtc.quadratic_magic_cli import run


def test_fresh_mixed_exact_full_states():
    rng=random.Random(15011)
    for i in range(48):
        n=3+i%3;c=[]
        for _ in range(35):
            g=rng.choice(['H','T','TDG','S','SDG','X','Y','Z','CZ','CX','CCZ','CCX','SWAP']);arity=3 if g in ('CCZ','CCX') else 2 if g in ('CZ','CX','SWAP') else 1;c.append((g,*rng.sample(range(n),arity)))
        init=rng.randrange(1<<n);a=QuadraticMagicSimulator(n,c,init);b=AffinePathBatchSimulator(n,c,init);aa=a.basis_amplitudes(list(range(1<<n)));bb=b.basis_amplitudes(list(range(1<<n)));assert aa==bb
        assert sum((z*z.conjugate() for z in aa),CZERO)==CONE


def test_odd_pair_and_isolated_exact_identities():
    assert verify_local_identities()
    cases=[([('H',0),('S',0),('H',0)],'odd'),([('H',0),('H',1),('CZ',0,1),('H',0),('H',1)],'pair'),([('H',0),('H',0)],'isolated')]
    for g,typ in cases:
        a=QuadraticMagicSimulator(2,g);assert any(e[0]==typ for e in a.events);b=AffinePathBatchSimulator(2,g);assert a.basis_amplitudes(list(range(4)))==b.basis_amplitudes(list(range(4)))


def test_certificate_corruption_and_budget():
    g=[('H',i) for i in range(8)]+[('CZ',i,j) for i in range(4) for j in range(4,8) if (i+j)%3]+[('T',0),('S',2)]+[('H',i) for i in range(8)];q=QuadraticMagicSimulator(8,g);args=[q.j,q.transformed,q.events,q.scalar,q.constraints,q.odds,q.twos,1_000_000];assert verify_quadratic_certificate(*args)[0]
    e=list(q.events);x=list(e[0]);x[-1]^=1;e[0]=tuple(x);b=args[:];b[2]=e;assert not verify_quadratic_certificate(*b)[0]
    b=args[:];b[6]+=1;assert not verify_quadratic_certificate(*b)[0]
    b=args[:];b[7]=1;assert not verify_quadratic_certificate(*b)[0]


def test_dense_rank_and_magic_parity_dependence():
    n=48;g=[('H',i) for i in range(n)]+[('CZ',i,j) for i in range(24) for j in range(24,48) if (i+j)%3];masks=[sum(1<<i for i in range(n) if (i+q)%4!=0) for q in range(3)]
    for m in masks+[masks[0]^masks[1],masks[1]^masks[2]]:
        bits=[i for i in range(n) if m>>i&1];target=bits[-1];fan=[('CX',i,target) for i in bits[:-1]];g+=fan+[('T',target)]+list(reversed(fan))
    g += [('H',i) for i in range(n)];q=QuadraticMagicSimulator(n,g);assert q.k<=3 and q.j>=45;assert q.verified;assert len(q.basis_amplitudes([0,1,2]))==3
    with TestCase().assertRaisesRegex(SeparatorLimit,'magic rank cap'):QuadraticMagicSimulator(n,g,max_magic_rank=1)


def test_high_magic_and_work_cap_fallback():
    n=8;g=[('H',i) for i in range(n)]+[('T',i) for i in range(n)]+[('H',i) for i in range(n)]
    with TestCase().assertRaisesRegex(SeparatorLimit,'magic rank cap'):QuadraticMagicSimulator(n,g,max_magic_rank=3)
    a,r=basis_query_portfolio(n,g,list(range(16)),max_magic_rank=3);assert r['route']=='R14-affine-path';assert a==AffinePathBatchSimulator(n,g).basis_amplitudes(list(range(16)))
    with TestCase().assertRaisesRegex(SeparatorLimit,'work cap'):QuadraticMagicSimulator(n,g,max_active_work=1)
    with TestCase().assertRaisesRegex(SeparatorLimit,'rank cap'):QuadraticMagicSimulator(n,[('H',i) for i in range(n)]*2,max_inert=1)


def test_exact_big_integer_and_unreachable():
    n=128;g=[('H',i) for i in range(n)]+[('CZ',i,j) for i in range(64) for j in range(64,128) if (i+j)%2==0];g+=list(reversed(g));q=QuadraticMagicSimulator(n,g);assert q.basis_amplitudes([0,1,2,(1<<127)])==[CONE,CZERO,CZERO,CZERO]
    q=QuadraticMagicSimulator(8,[('H',0),('CX',0,1)],initial=128);z=q.basis_amplitudes([0,128,131]);assert z[0]==CZERO and z[1]==z[2]!=CZERO


def test_portfolio_cli_and_constraints():
    n=16;g=[('H',i) for i in range(n)]+[('CZ',i,j) for i in range(8) for j in range(8,16) if i==j-8 or (i+j)%3==0]+[('T',0)]+[('H',i) for i in range(n)];r=run({'qubits':n,'circuit':g,'indices':[0,1,2,3]});assert r['route']['route']=='R15-quadratic-magic';assert r['route']['metrics']['independent_gauss_verified'];q=QuadraticMagicSimulator(n,g);assert [v['amplitude'] for v in r['outputs']]==[a.json() for a in q.basis_amplitudes([0,1,2,3])]


def test_dense_high_magic_both_routes_honestly_refuse():
    n=24;g=[('H',i) for i in range(n)]+[('CZ',i,j) for i in range(n) for j in range(i+1,n)]+[('T',i) for i in range(n)]+[('H',i) for i in range(n)]
    with TestCase().assertRaisesRegex(SeparatorLimit,'magic rank cap'):QuadraticMagicSimulator(n,g)
    with TestCase().assertRaisesRegex(SeparatorLimit,'cap'):AffinePathBatchSimulator(n,g)
    with TestCase().assertRaisesRegex(SeparatorLimit,'cap'):basis_query_portfolio(n,g,[0,1,2,3,4,5,6,7])
