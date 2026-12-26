import pytest
from axiom_gtc.omega_r11_subfield import tower_from_gf64
from axiom_gtc.omega_actual_tower import mul

def test_gf64_tower_basis_and_invalid_inner():
    p=29681291
    basis=[1<<i for i in range(24)]
    c=dict(degree=24,polynomial=p,left_to_poly=basis,right_to_poly=basis,poly_to_out=basis)
    terms=tower_from_gf64(c)
    assert len(terms)==105
    for i in range(24):
        for j in range(24):
            value=0
            for a,b,o in terms:
                if a>>i&1 and b>>j&1:value^=o
            assert value==mul(1<<i,1<<j,p)
    with pytest.raises(ValueError):tower_from_gf64(c,[(1,1,1)])
