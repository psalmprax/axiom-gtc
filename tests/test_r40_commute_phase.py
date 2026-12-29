import numpy as np
from random import Random
from itertools import product
from axiom_gtc.r40_commute_phase import commute,optimize_commutation,simplify_commuting
from axiom_gtc.r40_dynamic_phase import synthesize_dynamic_phase
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.intrinsic_phase_rank import stream_phase_signature

def matrix(g,n):
    m=np.zeros((1<<n,1<<n),complex)
    for x in range(1<<n):
        if g[0]=='CX':_,c,t=g;y=x^(((x>>c)&1)<<t);m[y,x]=1
        else:_,_,q,a=g;m[x,x]=np.exp(1j*a.as_float()*((x&q).bit_count()%2))
    return m

def test_commutation_against_independent_dense():
    n=3;g=[('CX',i,j) for i in range(n) for j in range(n) if i!=j]+[('R',0,1<<i,A.pi(1,7)) for i in range(n)]
    for a,b in product(g,g):
        x,y=matrix(a,n),matrix(b,n);assert commute(a,b)==bool(np.allclose(x@y,y@x))

def test_cancel_and_schedule():
    p=(('CX',0,1),('R',0,1,A.pi(1,4)),('CX',0,1),('R',0,1,A.pi(1,4)))
    simple,removed,fused=simplify_commuting(p);assert removed==2 and fused==1
    r=optimize_commutation(2,p);assert r['cost']==(0,0,1) and stream_phase_signature(2,r['circuit'])==stream_phase_signature(2,p)
    rng=Random(4004)
    for _ in range(6):
        law=tuple(('R',0,m,A.pi(rng.randrange(1,8),4)) for m in rng.sample(range(1,32),18))
        c=synthesize_dynamic_phase(5,law)['circuit'];r=optimize_commutation(5,c)
        assert stream_phase_signature(5,r['circuit'])==stream_phase_signature(5,c)
        assert all(a<=b for a,b in zip(r['cost'],r['options']['literal']['cost']))

def test_order_verifier_matches_all_pairs():
    from axiom_gtc.r40_commute_phase import verify_order
    rng=Random(4005);g=[('CX',i,j) for i in range(4) for j in range(4) if i!=j]+[('R',0,1<<i,A.pi(1,4)) for i in range(4)]
    for _ in range(50):
        p=rng.choices(g,k=15);order=list(range(len(p)))
        # Generate mostly near-legal permutations and some arbitrary.
        for _ in range(3):i=rng.randrange(len(p)-1);order[i],order[i+1]=order[i+1],order[i]
        pos={q:i for i,q in enumerate(order)}
        assert verify_order(p,order)==all(pos[i]<pos[j] or commute(p[i],p[j]) for i in range(len(p)) for j in range(i+1,len(p)))

def test_r40_router_explicit_resource_caps():
    from axiom_gtc.r40_phase_compiler import compile_phase
    p=tuple(('R',0,m,A.pi(1,4)) for m in range(1,16))+ (('R',0,17,A.pi(1,4)),)
    r=compile_phase(5,p,enable_span=True)
    assert r['admitted'] and all(a<=b for a,b in zip(r['cost'],r['caps']))
    assert not compile_phase(5,p,phase_cap=0)['admitted']
