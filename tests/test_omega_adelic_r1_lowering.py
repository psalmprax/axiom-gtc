from axiom_gtc.omega_adelic import *
from axiom_gtc.omega_adelic_support import recover
from axiom_gtc.omega_adelic_nonlinear import discover
def test_arithmetic_proposals():
    r=optimize_square_chain(67,[1,2,3]);assert r["cycle_shift"]==0 and not r["poly_fused"]
    r=gauss_basis([1,2],[45,89]);assert abs(r["transform"][0][0]*r["transform"][1][1]-r["transform"][0][1]*r["transform"][1][0])==1
    r=recover(11,[2,1,7,0],2);assert sorted(r["support"])==[[1,3],[2,5]]
def test_nonlinear_trace_proposal():
    ev=[(49,(0,1,840),None,None),(16,(840,),None,None)]
    assert discover(ev,{0:[840]},[1],{1:[840]})[1][840]==[[0,1]]
