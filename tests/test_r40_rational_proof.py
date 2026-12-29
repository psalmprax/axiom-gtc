from axiom_gtc.r40_rational_proof import *
X0=('x',);C=lambda n:('c',n);P=lambda a,b:('p',a,b);M=lambda a,b:('m',a,b);D=lambda a,b:('d',a,b);diff=lambda a:('D',a)
def test_rational_cancellation_domain_not_equal():
    a=D(M(X0,P(X0,C(1))),X0);b=P(X0,C(1));ok,ce,p=rational_verify(a,b)
    assert not ok and not p['domain_equal'];w,expected=ce
    assert witness_signatures([a,b],w)[0]!=witness_signatures([a,b],w)[1]
def test_complex_algebraic_witness():
    q=P(M(X0,X0),C(1));a=D(q,q);ok,ce,p=rational_verify(a,C(1))
    assert not ok and ce[0][0]=='alg' and ce[0][1]==('1','0','1')
def test_derivative_domain_and_value():
    q=P(X0,C(3));a=diff(D(q,q));b=D(C(0),q)
    assert rational_verify(a,b)[0] and not rational_verify(a,C(0))[0]
    a=diff(M(q,q));b=M(C(2),q);assert rational_verify(a,b)[0]
    a=diff(D(C(1),q));b=D(C(-1),M(q,q));assert rational_verify(a,b)[0]
def test_algebraic_taylor_cache_exact():
    q=P(M(X0,X0),C(1));w=('alg',('1','0','1'))
    a=[q,D(C(1),q),diff(M(X0,X0)),X0,C(0)];stats={};v=witness_signatures(a,w,stats)
    assert v==[witness_signatures([e],w)[0] for e in a] and v[0]==('value','0') and v[1]==('undefined',)
    assert v[2]==('value','0','2') and stats['cache_hits']>0
def test_empty_domain():
    assert not rational_verify(D(X0,C(0)),C(0))[0]
    assert rational_verify(D(X0,C(0)),diff(D(C(3),C(0))))[0]
