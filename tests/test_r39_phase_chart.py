from random import Random
from itertools import permutations
from axiom_gtc.r39_phase_chart import _exact_tour,_tour_cost,synthesize_phase_chart
from axiom_gtc.continuous_heisenberg import PhaseAngle as A

def test_exact_tour_against_exhaustive():
    rng=Random(3904)
    for _ in range(20):
        p=1;points=rng.sample(list(range(3,32,2)),7)
        assert _tour_cost(_exact_tour(tuple(points),p),p)==min(_tour_cost(x,p) for x in permutations(points))

def test_full_chart_basis_and_phase():
    rng=Random(3905)
    for _ in range(8):
        p=tuple(('R',0,m,A.pi(rng.randrange(1,8),4)) for m in rng.sample(range(1,64),24))
        r=synthesize_phase_chart(6,p,chart_steps=16)
        for o in r['options'].values():
            assert o['cost'][0]==r['options']['r38_walk']['cost'][0]
            for x in range(64):
                want=sum(int(4*a.p)*((m&x).bit_count()%2) for _,_,m,a in p)%8
                y=x;k=0
                for op,*w in o['circuit']:
                    if op=='CX':c,t=w;y^=((y>>c)&1)<<t
                    else:_,m,a=w;k+=int(4*a.p)*((m&y).bit_count()%2)
                assert y==x and k%8==want

def test_continuous_phase_without_quantization():
    from fractions import Fraction
    import cmath
    from axiom_gtc.r39_phase_chart import synthesize_continuous_chart
    rng=Random(3907)
    for _ in range(8):
        p=tuple(('R',0,m,A(Fraction(rng.randrange(-7,8),17),Fraction(rng.randrange(-7,8),11))) for m in rng.sample(range(1,64),24))
        r=synthesize_continuous_chart(6,p,chart_steps=16)
        for o in r['options'].values():
            for x in range(64):
                want=sum(a.as_float()*((m&x).bit_count()%2) for _,_,m,a in p)
                y=x;phase=0.
                for op,*w in o['circuit']:
                    if op=='CX':c,t=w;y^=((y>>c)&1)<<t
                    else:_,m,a=w;phase+=a.as_float()*((m&y).bit_count()%2)
                assert y==x and abs(cmath.exp(1j*phase)-cmath.exp(1j*want))<1e-12

def test_resource_caps_and_continuous_admission():
    from fractions import Fraction
    from axiom_gtc.r39_phase_compiler import compile_joint_phase,compile_continuous_chart
    p=tuple(('R',0,m,A.pi(1,4)) for m in range(1,16))+ (('R',0,17,A.pi(1,4)),)
    r=compile_joint_phase(5,p)
    assert r['admitted'] and all(a<=b for a,b in zip(r['cost'],r['limits']))
    assert not compile_joint_phase(5,p,t_cap=0)['admitted']
    p=(('R',0,3,A(Fraction(2,7),Fraction(1,9))),('R',0,7,A(Fraction(1,11),Fraction(2,13))))
    r=compile_continuous_chart(3,p)
    assert r['admitted'] and r['cost'][0]==2
    assert not compile_continuous_chart(3,p,rotation_cap=1)['admitted']
