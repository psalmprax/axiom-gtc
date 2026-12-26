import pytest
from axiom_gtc.omega_interval_allocation import allocate
from axiom_gtc.omega_scientific_kernels import actual_binary

@pytest.mark.parametrize("row", [(-1,0,2,"HMR"),(1,0.5,2,"ZERO"),(True,0,2,"END"),(1,0,2,"BAD"),(1,0,2)])
def test_bad_lifetimes(row):
    with pytest.raises(ValueError):allocate([row])

def test_overlap_rejected():
    with pytest.raises(ValueError):allocate([(1,0,2,"ZERO"),(1,1,3,"END")])

@pytest.mark.parametrize("n",[12,24])
def test_one_degree(n):
    rows=actual_binary([{"model":{"degree":n,"tensor":[[int(i==j) for j in range(n)] for i in range(n)]}}])
    assert len(rows)==1 and rows[0]["degree"]==n

def test_empty_and_malformed():
    assert actual_binary([])==[]
    with pytest.raises(ValueError):actual_binary([{"model":{"degree":12,"tensor":[[1]]}}])
