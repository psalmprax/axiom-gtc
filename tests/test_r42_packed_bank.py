from itertools import combinations,product
from random import Random
from axiom_gtc.r42_packed_bank import *
from axiom_gtc.r41_series_transcript import quotient_encode_inplace,quotient_rational
from axiom_gtc.r41_generic_oracle import simulate_signed

def synd(f,n,js,es):
    a=[0]*n
    for j,e in zip(js,es):
        for k in range(n):a[k]^=f.mul(e,f.power(f.primitive,(k+1)*j))
    return a

def test_packed_all_small():
    f=Field(3);n=4;masks=[1,2,3,4,5,6,7];cache={};cnt=0
    for w in range(3):
        for js in combinations(range(7),w):
            for es in product(range(1,8),repeat=w):
                sy=synd(f,n,js,es);tr=sy.copy();quotient_encode_inplace(tr,f);degrees=tuple(d for _,d,_,_ in quotient_blocks(tr))
                packed,t=encode(tr.copy(),f);assert t==w
                assert decode(packed.copy(),t,f)==tr
                assert {j:e for j in range(7) if (e:=value_at(packed,t,f.power(f.primitive,j),f))}==dict(zip(js,es))
                for incremental in (False,True):
                    key=(degrees,incremental)
                    if key not in cache:cache[key]=tuple(full_oracle(n,3,degrees,masks,incremental))
                    x=sum(v<<(3*i) for i,v in enumerate(sy));y,phase=simulate_signed(x,cache[key])
                    assert y==x and phase==sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2,(sy,degrees,packed,y,phase)
                cnt+=1
    assert cnt==1079

def test_arbitrary_complete_transcript_basis():
    f=Field(3);rng=Random(42)
    for degrees in ((1,1,1),(3,),(1,3,2),(4,1),(2,2)):
        n=2*sum(degrees);g=tuple(packed_gates(n,3,degrees))
        assert max(i for o,q in g for i in q)<n*3+6
        for _ in range(35):
            a=[]
            for d in degrees:a+=[0]*(d-1)+[rng.randrange(1,8)]+[rng.randrange(8) for _ in range(d)]
            b,t=encode(a.copy(),f)
            assert decode(b.copy(),t,f)==a
            x=sum(v<<(3*i) for i,v in enumerate(a));y=simulate_signed(x,g)[0]
            assert y==sum(v<<(3*i) for i,v in enumerate(b))
            assert simulate_signed(y,g[::-1])[0]==x

def test_incomplete_rejection():
    import pytest
    f=Field(3)
    with pytest.raises(ValueError):encode([0,0,1,1],f)
    with pytest.raises(ValueError):decode([0,0,0,0],2,f)
    with pytest.raises(ValueError):decode([1,1,0,1],1,f)

def test_counts_and_one_coherent_dynamic_circuit():
    from collections import Counter
    f=Field(3);n=4;masks=[1,2,3,4,5,6,7]
    for t in (1,2):
        for inc in (False,True):
            assert +Counter(scan_counts(n,3,t,masks,inc))==Counter(o for o,q in scan_gates(n,3,t,masks,inc))
    g=tuple(dynamic_small_oracle(3,masks,True));cnt=0
    for w in range(3):
        for js in combinations(range(7),w):
            for es in product(range(1,8),repeat=w):
                sy=synd(f,n,js,es);x=sum(v<<(3*i) for i,v in enumerate(sy));y,phase=simulate_signed(x,g)
                assert y==x and phase==sum((e&masks[j]).bit_count() for j,e in zip(js,es))%2,(sy,y,phase)
                cnt+=1
    assert cnt==1079

def test_syndrome_character_exact_and_negative():
    from axiom_gtc.r42_syndrome_character import dual_tables,propose,eval_poly,linear_phase,validate_decomposition
    f=Field(3);fw,_=dual_tables(3)
    coeff=[5,2,7,3];m=[fw[f.mul(x,eval_poly(coeff,x,f))] for x in f.anti[:7]]
    c,r=propose(m,4,3);assert c==coeff and r==[0]*7
    m[2]^=1;c,r=propose(m,4,3);assert any(r) and validate_decomposition(m,c,r,3)
    for w in range(3):
        for js in combinations(range(7),w):
            for es in product(range(1,8),repeat=w):
                sy=synd(f,4,js,es)
                assert linear_phase(sy,c,3)^ (sum((e&r[j]).bit_count() for j,e in zip(js,es))&1)==sum((e&m[j]).bit_count() for j,e in zip(js,es))&1
