from itertools import combinations,product
from collections import Counter
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.r43_bidirectional_bank import oracle,counts,layout,simulate_bitsliced,enter_swaps,flip_formulas
from axiom_gtc.r43_routed_bank import oracle as routed_oracle
from axiom_gtc.r43_cursor import transcript as cursor_transcript
from axiom_gtc.r43_routed_bank import shared_packed,pad,scan_gates

def panel(n):
    f=Field(3);inputs=[];phase=0
    for w in range(n//2+1):
        for js in combinations(range(7),w):
            for es in product(range(1,8),repeat=w):
                sy=[0]*n
                for j,e in zip(js,es):
                    for i in range(n):sy[i]^=f.mul(e,f.power(f.primitive,(i+1)*j))
                inputs.append(sum(v<<(i*3) for i,v in enumerate(sy)))
                phase|=(sum((e&(j+1)).bit_count() for j,e in zip(js,es))%2)<<(len(inputs)-1)
    assert len(set(inputs))==len(inputs)
    return inputs,phase

def test_full_domain_small_bidirectional():
    for n,total in ((4,1079),(6,13084),(8,97119)):
        x,p=panel(n);assert len(x)==total
        g=tuple(oracle(n,3,list(range(1,8))));assert counts(n,3,list(range(1,8)))['total_CCX']==Counter(o for o,q in g)['CCX']
        assert simulate_bitsliced(x,g,layout(n,3)[-1])==(True,p)
    assert layout(70,12)[-1]==887

def test_all_7770_full_width_routing_shapes():
    # Prefix reversal factorization is allowed to exchange zero groups,
    # but not any independent coefficient word.
    checked=0
    for M in range(1,36):
        for L in range(1,M+1):
            for dd in range(1,L+1):
                k=L-dd
                a=list(range(1,dd+2))+[0]*(dd-1)+list(range(dd+2,dd+2+2*k))+[0]*(2*(M-L))
                b=a.copy()
                for i,j in enter_swaps(M,L,dd):b[i],b[j]=b[j],b[i]
                for u,v,c in flip_formulas(M):
                    size=u*L+v*dd+c;a[:size]=reversed(a[:size])
                assert a==b,(M,L,dd,a,b)
                checked+=1
    assert checked==7770

def test_intermediate_routed_and_cursor_routes():
    from axiom_gtc.r43_routed_bank import layout as old_layout
    n=6;x,p=panel(n);m=list(range(1,8))
    g=tuple(routed_oracle(n,3,m));assert simulate_bitsliced(x,g,old_layout(n,3)[-1])==(True,p)
    tr=tuple(cursor_transcript(n,3));pa=tuple(shared_packed(n,3));pd=tuple(pad(n,3))
    g=tr+pa+pd+tuple(scan_gates(n,3,n//2,m))+pd[::-1]+pa[::-1]+tr[::-1]
    assert simulate_bitsliced(x,g,old_layout(n,3)[-1])==(True,p)
