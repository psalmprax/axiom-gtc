from random import Random
from itertools import combinations,product
from collections import Counter
from axiom_gtc.r44_rolling_tensor import selected_template,product_template
from axiom_gtc.r44_dual_reciprocal import *
from axiom_gtc.r44_residue_duality import *
from axiom_gtc.r44_residue_duality import oracle as residue_oracle
from axiom_gtc.r41_series_gates import simulate_basis
from axiom_gtc.r41_series_transcript import reciprocal_reference
from axiom_gtc.r41_generic_oracle import simulate_signed

def test_selected_rank_template():
    g=tuple((o,q) for o,q,*_ in selected_template(12));rng=Random(44)
    assert Counter(o for o,q in g)=={'CX':488,'CCX':42}
    for a,b in [(1<<i,1<<j) for i in range(12) for j in range(12)]+[(rng.randrange(4096),rng.randrange(4096)) for _ in range(512)]:
        c=rng.randrange(4096);x=a|(b<<12)|(c<<24);y=a|(b<<12)|((c^mul(a,b,12))<<24)
        assert simulate_basis(x,g)==y and simulate_basis(y,g[::-1])==x
        assert simulate_basis(x,tuple((o,q) for o,q in g if o!='CCX'))==x

def test_power_maps_abstract_full_and_gates():
    rng=Random(4402)
    for d in (3,6,12):
        f=field(d)
        for n in (1,2,4,8,15,35,70):
            for _ in range(8):
                a=[rng.randrange(1,f.size)]+[rng.randrange(f.size) for _ in range(n-1)]
                assert reciprocal(a,f)==reciprocal_reference(a,f)
    for d,n in ((3,4),(3,12),(6,12),(12,15)):
        f=field(d);flag=n*d+3*d
        for generator,counter in ((dual_reciprocal_gates,gate_counts),(charted_reciprocal_gates,charted_counts)):
            g=tuple(generator(n,d,0,flag));assert Counter(counter(n,d))==Counter(o for o,q in g)
            for sel in (0,1):
                for _ in range(6):
                    a=[rng.randrange(1 if sel else 0,f.size)]+[rng.randrange(f.size) for _ in range(n-1)];x=sum(v<<(d*i) for i,v in enumerate(a))|(sel<<flag)
                    ref=reciprocal_reference(a,f) if sel else a;y=sum(v<<(d*i) for i,v in enumerate(ref))|(sel<<flag)
                    assert simulate_signed(x,g)==(y,0) and simulate_signed(y,g[::-1])==(x,0)

def test_dual_mask_fft_and_all_small_phase_cases():
    rng=Random(4412)
    for d in (3,6,12):
        f=field(d);coeff=tuple(rng.randrange(f.size) for _ in range(f.order-1))+(1,)
        assert mask_polynomial(polynomial_masks(coeff,d),d)==coeff
    f=field(3);n=4;coeff=(4,3,7,1,6);m=polynomial_masks(coeff,3);g=tuple(residue_oracle(n,3,coeff))
    for w in range(3):
        for js in combinations(range(7),w):
            for es in product(range(1,8),repeat=w):
                a=[0]*n
                for j,e in zip(js,es):
                    for i in range(n):a[i]^=f.mul(e,f.power(f.primitive,(i+1)*j))
                x=sum(v<<(3*i) for i,v in enumerate(a));phase=sum((e&m[j]).bit_count() for j,e in zip(js,es))%2
                assert simulate_signed_z(x,g)==(x,phase)
