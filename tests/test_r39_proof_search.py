import numpy as np
from axiom_gtc.r39_proof_search import *
def test_witness_sieve_no_false_acceptance():
    c=[0,1,2,3];seen=[]
    def v(i):
        seen.append(i)
        return (True,None) if i==3 else (False,((2,),6))
    def evals(ids,x):return [6 if i==3 else 2 for i in ids]
    r=proof_search(c,[0,1,2,3],[1,1,1,1],v,evals,3)
    assert r['accepted']==3 and seen==[0,3]
    assert r['witness_evaluations']==3 and r['checks'][0]['sieved']==2

def test_polynomial_certification_and_alias():
    x,y,z=('v',0),('v',1),('v',2);p=lambda a,b:('p',a,b);m=lambda a,b:('m',a,b);s=lambda a,b:('s',a,b)
    a=p(m(x,y),m(x,z));b=m(x,p(y,z));ok,ce,meta=polynomial_verify(a,b)
    assert ok and ce is None and meta['grid_points']>=8
    q=p(a,m(('c',8),x));ok,ce,_=polynomial_verify(a,q)
    assert not ok and ce[0][0]!=0
    assert polynomial_eval(a,np.array([ce[0]]))[0]!=polynomial_eval(q,np.array([ce[0]]))[0]
    assert np.array_equal(polynomial_eval(a,np.array([[1,2,3]]))%8,polynomial_eval(q,np.array([[1,2,3]]))%8)

def test_polynomial_cap_refuses():
    x=('v',0);p=('m',x,x);e=('m',p,p)
    try:polynomial_verify(e,e,cap=2)
    except OverflowError:return
    assert False

def test_monotone_incumbent_and_minimum():
    candidates=[0,1,2,3,4];scores=[0,1,2,3,4];costs=[4,5,3,1,2]
    true={1,4}
    def v(i):return (True,None) if i in true else (False,((i,),7))
    def w(ids,point):return [7 if i in true else i for i in ids]
    a=static_search(candidates,scores,costs,v,3)
    b=monotone_proof_search(candidates,scores,costs,v,w,3)
    assert a['accepted']==1 and b['accepted']==4 and b['pool_minimum']
    assert costs[b['accepted']]<costs[a['accepted']]
