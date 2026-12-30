import numpy as np
import pytest
from importlib.util import find_spec
from unittest import SkipTest
if find_spec("stim") is None:
    raise SkipTest("optional dependency stim unavailable")
import stim
if find_spec("tesseract_decoder") is None:
    raise SkipTest("optional dependency tesseract_decoder unavailable")
from axiom_gtc.r38_detector_order import detector_order,decode_order,ORDERS

def test_full_permutations_and_equal_budget():
    dem=stim.DetectorErrorModel("""
        error(0.01) D0 D1 L0
        error(0.02) D1 D2
        error(0.003) D2 D3 L0
        error(0.005) D0 D3
        error(0.001) D3
        detector(0,0) D0
        detector(1,1) D1
        detector(2,2) D2
        detector(3,3) D3
    """)
    z=np.zeros((8,4),dtype=bool)
    for mode in ORDERS:
        order=detector_order(dem,mode);assert sorted(order)==list(range(4))
        pred,_,_,o=decode_order(dem,z,mode)
        assert not pred.any() and o==order
    assert detector_order(dem,"time-reverse")==tuple(reversed(range(4)))

def test_refusal():
    dem=stim.DetectorErrorModel("error(0.01) D0 L0")
    with pytest.raises(ValueError):detector_order(dem,"time-reverse")
    with pytest.raises(ValueError):detector_order(dem,"nonsense")
    with pytest.raises(ValueError):decode_order(dem,np.zeros((2,2)),"index")
