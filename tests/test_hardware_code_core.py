import pytest
from axiom_gtc.hardware_code_core import strip

def test_bell_and_single_factors():
    d=strip(4,[3,4],[3])
    assert d['n']==1 and d['sx']==d['sz']==[]
    assert {r['kind'] for r in d['factors']}=={'bell','single'}
    with pytest.raises(ValueError):strip(2,[1],[1])
