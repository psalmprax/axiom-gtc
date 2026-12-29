from random import Random
from axiom_gtc.r41_generic_oracle import *
from axiom_gtc.r41_series_transcript import Field,quotient_encode_inplace,quotient_blocks
from axiom_gtc.r41_inplace_field import inverse_gates,inverse_scratch,scale_gates
from axiom_gtc.r41_series_gates import simulate_basis
from axiom_gtc.omega_tower_field import inv
from axiom_gtc.r41_qd import execute

def test_inplace_inverse_all_gf12():
    f=Field(12);g=inverse_gates(12);assert max(i for o,q in g for i in q)<30
    assert inverse_scratch(12)==18
    for x in range(4096):assert simulate_basis(x,g)==f.inv(x)

def test_nonzero_control_and_qd_reversible():
    rng=Random(4105);f=Field(6)
    for div in (False,True):
        g=scale_gates(6,div)
        for _ in range(100):
            a=rng.randrange(64);b=rng.randrange(1,64);res=simulate_basis(a|(b<<6),g)
            assert res==f.mul(a,f.inv(b) if div else b)|(b<<6)
    f=Field(12);accepted=0
    for _ in range(30):
        a=[rng.randrange(1,4096) for i in range(12)]
        try:
            r=execute(a,f);assert execute(r,f,True)==a;accepted+=1
        except ValueError:pass
    assert accepted>=20

def test_generic_full_small_phase_oracle():
    f=Field(3);rng=Random(4106);n=4;masks=[rng.randrange(8) for j in range(7)]
    g=tuple(full_oracle(n,3,masks));assert max(i for o,q in g for i in q)<oracle_width(n,3)
    count=0
    for _ in range(200):
        js=rng.sample(range(7),2);es=[rng.randrange(1,8) for j in js];sy=[0]*n
        for j,e in zip(js,es):
            for k in range(n):sy[k]^=f.mul(e,f.power(f.primitive,(k+1)*j))
        q=sy.copy();quotient_encode_inplace(q,f);blocks=quotient_blocks(q)
        if len(blocks)!=2 or not all(d==1 and complete for _,d,_,complete in blocks):continue
        x=sum(v<<(3*i) for i,v in enumerate(sy));y,phase=simulate_signed(x,g)
        assert y==x and phase==sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2,(sy,q,y,phase)
        count+=1
    assert count>60
    assert oracle_counts(n,3,masks)['total_CCX_exact']==sum(o=='CCX' for o,q in g)
