import numpy as np
import pytest
from axiom_gtc.omega_tensor_roadmap import refine,packed_bilinear,alternate_tower_terms
from axiom_gtc.omega_actual_tower import mul

def direct(terms,a,b):
    v=0
    for x,y,z in terms:
        if (x&a).bit_count()%2 and (y&b).bit_count()%2:v^=z
    return v

def test_pair_moves_and_packed_complete():
    t=((1,3,7),(1,2,6),(2,3,1),(2,3,1))
    r=refine(3,t);assert r['cost']<r['original_cost']
    a=np.repeat(np.arange(8),8);b=np.tile(np.arange(8),8)
    expect=np.array([direct(t,int(x),int(y)) for x,y in zip(a,b)])
    assert np.array_equal(expect,packed_bilinear(3,r['terms'],a,b))
    with pytest.raises(ValueError):packed_bilinear(3,t,[8],[0])
    with pytest.raises(ValueError):refine(3,[(1,0,2)])
    with pytest.raises(ValueError):refine(3,t,steps=129)

@pytest.mark.parametrize('chart',['infinity','shifted_infinity'])
def test_projective_chart_on_known_field(chart):
    # GF(2^12) x^12+x^6+x^4+x+1, identity coordinate maps.
    n=12;p=0x1053;basis=[1<<i for i in range(n)]
    c={'degree':n,'polynomial':p,'left_to_poly':basis,'right_to_poly':basis,'poly_to_out':basis}
    terms=alternate_tower_terms(c,chart=chart)
    assert len(terms)==42
    for a in basis:
        for b in basis:assert direct(terms,a,b)==mul(a,b,p)
