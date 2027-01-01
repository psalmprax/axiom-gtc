from fractions import Fraction as F
import numpy as np
import pytest
from axiom_gtc.qwp_signed_posterior import IncrementalWalsh,ratio_kernel
from axiom_gtc.hardware_posterior import posterior
from axiom_gtc.qwp_quantum_processor import compile_gates,execute

def test_full_signed_and_ratio():
    loc=[[(1,F(1,10)),(5,F(1,20)),(3,F(1,30))],[(2,F(1,8)),(4,F(1,16))]]
    a=IncrementalWalsh(2,loc);old=a.transform(1)
    mat,dec,_=posterior(loc,2,1);assert np.allclose(old,mat[0]-mat[1]);assert np.array_equal(old<0,dec)
    new=[(m,p*F(3,2)) for m,p in loc[0]]
    mask,k=ratio_kernel(loc[0],new,2);got=sum(w*old[np.arange(4)^int(m)] for m,w in zip(mask,k))
    a.patch([(loc[0],new,1)]);assert np.allclose(got,a.transform(1))
    assert np.allclose(a.transform(1),IncrementalWalsh(2,[new,loc[1]]).transform(1))
    before=a.transform(1)
    with pytest.raises(ValueError):a.patch([(loc[0],new,1)])
    with pytest.raises(ValueError):a.patch([(loc[0],loc[0],1)])
    with pytest.raises(ValueError):a.patch([(new,[(1,F(3,4))],1)])
    assert np.array_equal(a.transform(1),before)
def test_projection_and_invalid():
    loc=[[(3,F(1,20)),(15,F(1,20))],[(8,F(1,7))]]
    a=IncrementalWalsh(3,loc)
    full=a.transform(1);m=a.transform(1,[2,0])
    assert np.allclose(m,[sum(full[k] for k in range(8) if (((k>>2)&1)|((k&1)<<1))==i) for i in range(4)])
    with pytest.raises(ValueError):a.transform(1,[0,0])
    with pytest.raises(ValueError):IncrementalWalsh(2,[[(1,F(1,2))]])
def test_phase_cancel_and_entanglement():
    p=compile_gates(2,[("H",0),("CX",0,1),("T",0),("TDG",0)])
    assert len(p["gates"])==2
    ex=execute(p);mp=execute(p,"mps")
    assert complex(ex.pauli_expectation(3,0))==1
    assert np.allclose(np.abs(mp.statevector())**2,[.5,0,0,.5])
    with pytest.raises(ValueError):compile_gates(2,[("CX",1,1)])
