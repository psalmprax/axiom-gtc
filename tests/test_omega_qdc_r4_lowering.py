from axiom_gtc.omega_qdc_virtual import propose
from axiom_gtc.omega_qdc_symbolic import lower_symbolic
from axiom_gtc.omega_qdc_projection import dependencies

def test_virtual_basic():
    e=[(33,(0,840),None,None),(33,(840,1),None,None),(80,(840,),0,None)]
    r=propose(e,{0:[840]})
    assert r['ranges']==[(840,0,2)]
    assert r['steps'][1]['body']==[(33,(0,1),None,None)]
    assert dependencies(e,{0:[840]},[1],{1:[840]})[1]=={840:[0]}

def test_shared_product_chain():
    p={'inputs':8,'outputs':[[15,23,39],[15,23,39]],'phase':[]}
    w,a=lower_symbolic(p,[]);v,b=lower_symbolic(p,[7])
    assert len(b)<len(a) and w==v
