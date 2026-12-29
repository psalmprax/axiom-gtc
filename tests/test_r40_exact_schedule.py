from axiom_gtc.r40_exact_schedule import lower_bound,exact_schedule
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.intrinsic_phase_rank import stream_phase_signature
import pytest

def test_independent_lower_bound_and_solver():
    pytest.importorskip('ortools')
    g=(('CX',0,1),('CX',2,3),('R',0,2,A.pi(1,4)),('R',0,8,A.pi(1,4)),('CX',0,1),('CX',2,3))
    r=exact_schedule(4,g)
    assert r['cost'][2]==3 and r['independent_optimum'] and lower_bound(g)['lower']==3
    assert stream_phase_signature(4,r['circuit'])==stream_phase_signature(4,g)
