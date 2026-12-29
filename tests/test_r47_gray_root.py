from random import Random
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.r45_projective import Emitter,simulate_lanes
from axiom_gtc.r45_measured_root import scan,count
from axiom_gtc.r47_gray_root import optimized_basis,points,translation_cost,translation_template,gray_scan

def peval(co,x,f):
    y=0
    for a in reversed(co):y=f.mul(y,x)^a
    return y

def test_translation_signed_values_and_inverse():
    rng=Random(4711)
    for d,m in [(3,1),(3,3),(3,7),(6,5),(12,35)]:
        f=Field(d);a=rng.randrange(1,f.size);b=Emitter();w=2*m*d;xs=[rng.getrandbits(w) for _ in range(24)]
        g=translation_template(m,d,a);y,p,c=simulate_lanes(xs,w,g);assert p==0
        assert c.get('CX',0)==translation_cost(m,d,a)[0]
        for x,z in zip(xs,y):
            r=[(x>>(d*i))&(f.size-1) for i in range(m)];q=[(x>>(d*(m+i)))&(f.size-1) for i in range(m)]+[1]
            rr=[(z>>(d*i))&(f.size-1) for i in range(m)];qq=[(z>>(d*(m+i)))&(f.size-1) for i in range(m)]+[1]
            for k in range(8):
                t=rng.randrange(f.size);assert peval(rr,t,f)==peval(r,t^a,f);assert peval(qq,t,f)==peval(q,t^a,f)
        z,p,_=simulate_lanes(y,w,g);assert z==xs and p==0

def test_gray_full_small_runtime_masks():
    rng=Random(4712)
    for d,m in [(3,1),(3,3),(6,5)]:
        f=Field(d);basis=optimized_basis(m,d);assert len(list(points(d,basis)))==f.order
        xs=[rng.getrandbits(2*m*d) for _ in range(32)];cb={i:0 for i in range(f.order*d)};want=0
        for lane,x in enumerate(xs):
            r=[(x>>(d*i))&(f.size-1) for i in range(m)];q=[(x>>(d*(m+i)))&(f.size-1) for i in range(m)]+[1]
            for j in range(f.order):
                mask=rng.randrange(f.size);z=f.anti[j]
                for k in range(d):cb[j*d+k]|=((mask>>k)&1)<<lane
                if not peval(q,z,f):want^=((peval(r,z,f)&mask).bit_count()&1)<<lane
        for route in [scan,gray_scan]:
            b=Emitter();b.cbit=f.order*d;y,p,c=simulate_lanes(xs,2*m*d+d-1,route(m,d,b),seed=4713,initial_classical=cb)
            assert y==xs and p==want and c['CCX']==count(d)
