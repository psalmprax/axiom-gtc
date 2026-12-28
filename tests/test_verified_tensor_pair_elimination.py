import random
import pytest
from axiom_gtc.verified_tensor_pair_elimination import pair_eliminate,restore_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.modular_phase_geometry import _split

def value(program,x):
    return sum(_split(a)[0]*((z&x).bit_count()&1) for _,_,z,a in program)%8

def test_four_dimensional_identity_eliminates():
    x=pair_eliminate(4,range(1,16),max_pairs=500,max_rounds=16)
    assert x['t']==0
    p=tuple(('R',0,m,A.pi(1,4)) for m in range(1,16));r=restore_phase(4,p,x['masks'])
    assert all(value(p,v)==value(r,v) for v in range(16))

def test_random_exact_complete_phase_replay():
    rng=random.Random(92173)
    for n in range(2,9):
        for _ in range(8):
            masks=[rng.randrange(1<<n) for i in range(20)];p=tuple(('R',0,m,A.pi(rng.randrange(1,8,2),4)) for m in masks if m)
            x=pair_eliminate(n,masks,max_pairs=600,max_rounds=8)
            assert x['t']<=x['original_t']
            r=restore_phase(n,p,x['masks'])
            assert all(value(p,v)==value(r,v) for v in range(1<<n))

def test_invalid_and_budget():
    with pytest.raises(ValueError):pair_eliminate(4,[16])
    with pytest.raises(ArithmeticError):restore_phase(3,(('R',0,1,A.pi(1,4)),),[2])
    x=pair_eliminate(5,range(1,25),max_pairs=1)
    assert x['attempted_differences']<=1
