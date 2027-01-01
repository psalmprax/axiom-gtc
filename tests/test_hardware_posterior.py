import numpy as np
from fractions import Fraction as F
from axiom_gtc.hardware_posterior import posterior

def test_full_categorical_posterior():
    ls=[[(1,F(1,10)),(2,F(2,10)),(3,F(1,10))],[(4,F(1,5)),(5,F(1,10))],[(3,F(1,10))]]
    cur={0:F(1)}
    for loc in ls:
        nxt={}
        for mask,p in cur.items():
            for e,q in [(0,1-sum(p for _,p in loc)),*loc]:
                nxt[mask^e]=nxt.get(mask^e,F(0))+p*q
        cur=nxt
    p,d,r=posterior(ls,2,1)
    np.testing.assert_allclose(p.ravel(),[float(cur.get(k,0)) for k in range(8)],atol=1e-14)
    assert np.array_equal(d,np.argmax(p,axis=0)) and r["negative_mass"]<1e-14
