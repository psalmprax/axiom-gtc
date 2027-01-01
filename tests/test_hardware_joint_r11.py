from fractions import Fraction
from itertools import product
import numpy as np
import pytest
from axiom_gtc.hardware_joint_search import SIZES,size,domain,systematic,screen,certify,global_rank,inverse_rank
from axiom_gtc.hardware_mass_bound import quantize,dense_lower,dense_claim,lower_mass

def test_systematic_rank_and_geometry():
    for n in SIZES:
        for i in (0,size(n)//2,size(n)-1):
            assert inverse_rank(global_rank(n,i))==(n,i)
            x,z=systematic(n,i);assert not any((a&b).bit_count()%2 for a in x for b in z)
    assert domain()>10**13
    seen={systematic(7,i) for i in range(256)}
    assert len(seen)==256
    good=next(x for i in range(size(7)) if (x:=screen(7,i)) is not None)
    c=certify(good)
    assert c["k"]==1 and min(c["dx"],c["dz"])>=3
    with pytest.raises(ValueError):systematic(7,size(7))
    with pytest.raises(ValueError):size(7.0)

def test_rational_mass_certificate():
    locs=[[(1,Fraction(1,8)),(3,Fraction(1,8))],[(2,Fraction(1,4))]]
    q=quantize(locs,64);v=dense_lower(q,2,64)
    want=[Fraction(0)]*4
    for a,b in product([(0,Fraction(3,4)),*locs[0]],[(0,Fraction(3,4)),*locs[1]]):
        want[a[0]^b[0]]+=a[1]*b[1]
    assert list(v)==[int(64*p)for p in want]
    dec=(v[2:]>v[:2]).astype(np.uint8)
    claim=dense_claim(v,dec,64)
    sparse,support=lower_mass(q,lambda s:dec[s%2]==s//2,cap=4,scale=64)
    assert claim==sparse
    with pytest.raises(ValueError):dense_lower(q,2,2**32)
    with pytest.raises(ValueError):quantize([[(1,Fraction(2))]])
