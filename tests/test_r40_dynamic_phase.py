from random import Random
from fractions import Fraction
import cmath
from axiom_gtc.r40_dynamic_phase import synthesize_dynamic_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.intrinsic_phase_rank import stream_phase_signature

def test_full_symbolic_and_independent_basis():
    rng=Random(4001)
    for continuous in (False,True):
        for _ in range(5):
            p=tuple(('R',0,m,A(Fraction(rng.randrange(1,8),17),Fraction(rng.randrange(1,8),11)) if continuous else A.pi(rng.randrange(1,8),4)) for m in rng.sample(range(1,64),24))
            r=synthesize_dynamic_phase(6,p,continuous=continuous,seed_chart=(('CX',0,1),('CX',4,3)))
            assert all(a<=b for a,b in zip(r['cost'],r['options']['r39']['cost']))
            for v in r['options'].values():
                assert stream_phase_signature(6,v['circuit'])==stream_phase_signature(6,p)
                for x in range(64):
                    want=sum(a.as_float()*((m&x).bit_count()%2) for _,_,m,a in p);actual=0.;y=x
                    for op,*w in v['circuit']:
                        if op=='CX':c,t=w;y^=((y>>c)&1)<<t
                        else:_,m,a=w;actual+=a.as_float()*((m&y).bit_count()%2)
                    assert x==y and abs(cmath.exp(1j*want)-cmath.exp(1j*actual))<1e-12

def test_baseline_mismatch_and_empty():
    import pytest
    with pytest.raises(ValueError):synthesize_dynamic_phase(2,(('R',0,3,A.pi(1,4)),),baseline=())
    r=synthesize_dynamic_phase(2,())
    assert r['cost']==(0,0,0)
