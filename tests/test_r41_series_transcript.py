from itertools import product,combinations
from random import Random
from axiom_gtc.r41_series_transcript import *
from axiom_gtc.r41_series_gates import *

def test_exhaustive_arbitrary_gf4():
    f=Field(2)
    for a0 in product(range(4),repeat=4):
        a=list(a0);t=a.copy();quotient_encode_inplace(t,f);quotient_decode_inplace(t,f);assert t==a
        t=a.copy();fixed_generic_encode_inplace(t,f);fixed_generic_decode_inplace(t,f);assert t==a
        if a[0]:
            t=a.copy();scaled_reciprocal_inplace(t,0,f);assert t==reciprocal_reference(a,f)
        if a[0]==1:
            t=execute_unit_plan(a.copy(),f);assert t==reciprocal_reference(a,f)

def test_actual_coherent_gate_lowering():
    f=Field(3);n=4;d=3;g=tuple(scaled_reciprocal_gates(n,d));count=scaled_counts(n,d)
    assert max(q for _,qs in g for q in qs)<count['width']
    from collections import Counter
    assert dict(Counter(o for o,q in g))==count['gates']
    for x in range(1<<(n*d)):
        a=[(x>>(d*i))&7 for i in range(n)]
        want=reciprocal_reference(a,f) if a[0] else a
        expected=sum(v<<(d*i) for i,v in enumerate(want))
        y=simulate_basis(x,g);assert y==expected and simulate_basis(y,g[::-1])==x

def test_full_quotient_promise_and_constant_pilot():
    f=Field(3);n=4;rng=Random(4101)
    for w in range(3):
        for _ in range(30):
            js=rng.sample(range(7),w);es=[rng.randrange(1,8) for j in js];sy=[0]*n
            for j,e in zip(js,es):
                for k in range(n):sy[k]^=f.mul(e,f.power(f.primitive,(k+1)*j))
            t=sy.copy();quotient_encode_inplace(t,f)
            recovered={j:e for j in range(7) if (e:=quotient_error_value_at(t,f.power(f.primitive,j),f))}
            assert recovered==dict(zip(js,es))
            q=t.copy();quotient_decode_inplace(q,f);assert q==sy
    # Failed old constant-only degree case retained as falsification.
    sy=[0,3,7,5];t=sy.copy();encode_inplace(t,f);assert t==[0,3,7,4]
    dec={j:e for j in range(7) if (e:=error_value_at(t,f.power(f.primitive,-j),f))}
    assert dec!={0:2,6:4}
