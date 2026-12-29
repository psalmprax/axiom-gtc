from random import Random
from axiom_gtc.r45_projective import *
from axiom_gtc.r45_measured_root import root_mark,count

def test_projective_measured_small_forward_reverse():
    rng=Random(455);m=4;xs=[];ys=[]
    for _ in range(24):
        err={F.anti[j]:rng.randrange(1,4096) for j in rng.sample(range(4095),m)}
        S=[0]*(2*m)
        for x,e in err.items():
            for i in range(2*m):S[i]^=F.mul(e,F.power(x,i+1))
        out,heads,c,*_=direct_error_values(S,False);assert out==err
        xs.append(sum(v<<(i*12) for i,v in enumerate(S)));ys.append(sum(v<<(i*24) for i,v in enumerate(heads))|(c<<(24*m)))
    for fast in (False,True):
        b=Emitter();w=24*m+48+int(fast)
        y,p,a=simulate_lanes(xs,w,extract_gates(m,b,fast=fast));assert y==ys and p==0
        z,p,c=simulate_lanes(y,w,extract_gates(m,b,True,fast=fast),seed=4512);assert z==xs and p==0
    assert len(ktensor())==99

def test_runtime_measured_root_all_zero_patterns():
    rng=Random(456);d=12;width=35
    for offset in range(0,4096,64):
        xs=[];cb={j:0 for j in range(d)};want=0
        for i in range(64):
            q=offset+i;p=rng.randrange(4096);mask=rng.randrange(4096);xs.append(q|(p<<d))
            for j in range(d):cb[j]|=((mask>>j)&1)<<i
            want|=(int(q==0)*((p&mask).bit_count()%2))<<i
        b=Emitter();b.cbit=d
        y,phase,stats=simulate_lanes(xs,width,root_mark(b,tuple(range(d)),tuple(range(d,2*d)),tuple(range(d)),tuple(range(2*d,width))),seed=offset+1,initial_classical=cb)
        assert y==xs and phase==want and stats['CCX']==11
    assert count(12)==45045
