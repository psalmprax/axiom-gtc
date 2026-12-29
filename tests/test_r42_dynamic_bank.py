from itertools import combinations,product
from random import Random
from collections import Counter
from axiom_gtc.r42_dynamic_bank import *
from axiom_gtc.r42_clean_inverse import clean_inverse_gates
from axiom_gtc.r41_series_gates import simulate_basis
from axiom_gtc.r41_generic_oracle import simulate_signed
from axiom_gtc.r41_series_transcript import Field

def test_dirty_ladder_exhaustive_with_dirty_borrow():
    for m in (3,4,5):
        width=2*m-1;pos=tuple(range(m//2));neg=tuple(range(m//2,m));target=m
        g=tuple(dirty_mcx(pos,neg,target,width))
        for x in range(1<<width):
            selected=all(x>>q&1 for q in pos) and all(not(x>>q&1) for q in neg)
            assert simulate_signed(x,g)==(x^(int(selected)<<target),0)
    assert layout(70,12)[-1]==887

def test_clean_gf4096_inverse_all_values_and_scratch():
    f=Field(12);g=clean_inverse_gates(12)
    assert max(i for o,q in g for i in q)==35
    for x in range(4096):
        y=simulate_basis(x,g);assert y==x|(f.inv(x)<<12)
        assert simulate_basis(y,g[::-1])==x

def test_fast_general_all_small_with_no_classical_degree_selection():
    f=Field(3);n=6;masks=[1,2,3,4,5,6,7];width=layout(n,3)[-1]
    inputs=[];phase=0
    for w in range(4):
        for js in combinations(range(7),w):
            for es in product(range(1,8),repeat=w):
                a=[0]*n
                for j,e in zip(js,es):
                    for i in range(n):a[i]^=f.mul(e,f.power(f.primitive,(i+1)*j))
                inputs.append(sum(v<<(3*i) for i,v in enumerate(a)))
                phase|=(sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2)<<(len(inputs)-1)
    assert len(inputs)==13084 and len(set(inputs))==len(inputs)
    for generator,count in ((oracle,dynamic_counts),(fast_oracle,fast_counts)):
        g=tuple(generator(n,3,masks));assert max(i for o,q in g for i in q)<width
        assert Counter(o for o,q in g)['CCX']==count(n,3,masks)['total_CCX']
        assert simulate_bitsliced(inputs,g,width)==(True,phase)
