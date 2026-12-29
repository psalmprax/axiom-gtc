"""One routed nonlinear convolution per boundary, not one per degree shape.

At suffix m, M=(n-m)/2, L=t-m/2, d0=local Laurent degree, k=L-d0.
Route old Q in reverse order into first bank [c,Q[k-1],...,Q[0],0,...].
Second bank is [P_old coefficients, A coefficients ascending,0,...].
After normalization source B at index s=k+a contributes to targets
s-r with reversed Q coefficient r, 1<=r<=k. All targets are lower than
source so ascending source order preserves each source until last use.
Mask source once, then use unconditional product-XORs for the entire row.
"""
from functools import lru_cache
from collections import Counter
from .r41_series_gates import _word
from .r41_generic_oracle import _controlled
from .r42_packed_bank import _mul,_swap,_xor,scan_gates
from .r42_clean_inverse import clean_inverse,clean_inverse_scratch
from .r42_dynamic_bank import layout as old_layout,dirty_mcx,eq,_controlled_all,_controlled_product,masked_reciprocal,pad,simulate_bitsliced,ccx_mcx

def layout(n,d):
    B,k,t,a,s,h,w=old_layout(n,d)
    return B,k,t,a,s,h,w+2

def _mc(n,d,p,z,target):yield from dirty_mcx(p,z,target,layout(n,d)[-1])

def _search(n,d,words,address,control=()):
    """Binary search first nonzero among words with a virtual nonzero sentinel.
    For each selected prefix bin, next bit toggles iff left half is all zero.
    Padded bins beyond sentinel are unreachable from initial zero address.
    """
    size=len(words);bits=size.bit_length()
    if len(address)<bits:raise ValueError('address capacity')
    for b in range(bits-1,-1,-1):
        for prefix in range(1<<(bits-b-1)):
            lo=prefix<<(b+1);hi=lo+(1<<b)
            if lo<=size<hi:continue # sentinel in left half
            p,z=eq(address[b+1:bits],prefix)
            zs=tuple(q for j in range(lo,min(hi,size)) for q in _word(d,words[j]))
            yield from _mc(n,d,tuple(control)+p,z+zs,address[b])

def _parser_addr(n,d,protected):
    B,k,t,a,s,h,w=layout(n,d);used=set(B)|set(t)|set(protected)
    addr=tuple(q for q in range(n*d,w) if q not in used)[:(n//2).bit_length()]
    if len(addr)<(n//2).bit_length():raise ValueError('parser workspace')
    return addr

@lru_cache(None)
def boundaries(n,d,limit,protected=()):
    B,*_=layout(n,d);addr=_parser_addr(n,d,protected);out=[('X',(B[0],))]
    for i in range(limit):
        words=tuple(range(2*i,i+limit));bits=len(words).bit_length()
        sr=tuple(_search(n,d,words,addr[:bits]))
        out.extend(sr)
        for r in range(i+1,limit+1):
            p,z=eq(addr[:bits],r-i-1)
            out.extend(_mc(n,d,(B[i],)+p,z,B[r]))
        out.extend(sr[::-1])
    return tuple(out)

def _first(n,d,m,j,target,p=(),z=()):
    gap=tuple(q for i in range(m,j) for q in _word(d,i))
    yield from _mc(n,d,p,tuple(z)+gap,target)
    yield from _mc(n,d,p,tuple(z)+gap+_word(d,j),target)

def _transcript_select(n,d,j):
    B,k,t,a,s,h,w=layout(n,d);flags=boundaries(n,d,j//2,(s,))
    yield from flags
    for i in range(j//2+1):
        if 2*(j-i+1)<=n:yield from _first(n,d,2*i,j,s,(B[i],))
    yield from flags[::-1]

def transcript(n,d):
    B,k,t,a,s,h,w=layout(n,d)
    for j in range(n-1):
        sel=tuple(_transcript_select(n,d,j));yield from sel
        yield from masked_reciprocal(n,d,j,s)
        yield from sel[::-1]

def total_degree(n,d):
    B,k,t,a,s,h,w=layout(n,d);b=boundaries(n,d,n//2,())
    yield from b
    for r in range(1,n//2+1):
        for i,q in enumerate(t):
            if r>>i&1:yield from _mc(n,d,(B[r],),B[r+1:],q)
    yield from b[::-1]

def _active(n,d,m):
    B,k,t,a,s,h,w=layout(n,d);b=boundaries(n,d,m//2,(a,))
    yield from b
    for v in range(m//2+1,n//2+1):
        p,z=eq(t,v);yield from _mc(n,d,(B[m//2],)+p,z,a)
    yield from b[::-1]

def _inc(n,d,reg,bit,control=()):
    for j in range(len(reg)-1,bit,-1):
        yield from _mc(n,d,tuple(control)+reg[bit:j],(),reg[j])
    yield from _mc(n,d,tuple(control),(),reg[bit])

def _add_const(n,d,reg,value,control=()):
    for j in range(len(reg)):
        if value>>j&1:yield from _inc(n,d,reg,j,control)

def _add_reg(n,d,dst,src,control=()):
    for j,q in enumerate(src):yield from _inc(n,d,dst,j,tuple(control)+(q,))

def _leq(n,d,reg,v,target,active):
    # Disjoint prefix cases: equality or first differing bit is 0<1.
    p,z=eq(reg,v);yield from _mc(n,d,(active,)+p,z,target)
    for i in range(len(reg)):
        if v>>i&1:
            p,z=eq(reg[i+1:],v>>(i+1));yield from _mc(n,d,(active,)+p,z+(reg[i],),target)

def _swaps(desired):
    labels=list(range(len(desired)));out=[]
    for i,x in enumerate(desired):
        j=labels.index(x)
        if i!=j:out.append((i,j));labels[i],labels[j]=labels[j],labels[i]
    return tuple(out)

@lru_cache(None)
def enter_swaps(M,L,dd):
    k=L-dd;Z=list(range(dd-1));c=dd-1;A=list(range(dd,2*dd));P=list(range(2*dd,2*dd+k));Q=list(range(2*dd+k,2*L));tail=list(range(2*L,2*M))
    return _swaps([c]+Q[::-1]+Z+tail[:M-L]+P+A[::-1]+tail[M-L:])

@lru_cache(None)
def merge_swaps(M,L):
    return _swaps(list(range(L))+list(range(M,M+L))+list(range(L,M))+list(range(M+L,2*M)))

def _route(n,d,m,swaps,flag,h):
    for i,j in swaps:yield from _controlled_all(_swap(_word(d,m+i),_word(d,m+j)),flag,h)

def _scale(n,d,x,b,e,temp,flag,h):
    yield from _xor(x,temp);yield 'X',(b[0],)
    yield from _controlled_product(x,b,temp,d,flag,h)
    yield 'X',(b[0],);yield from _swap(x,temp);yield from _xor(x,temp);yield 'X',(e[0],)
    yield from _controlled_product(x,e,temp,d,flag,h);yield 'X',(e[0],)

def shared_packed(n,d):
    B,k,t,active,sel,h,w=layout(n,d);base=n*d
    ci=tuple(range(base,base+d));temp=tuple(range(base+d,base+2*d))
    for m in range(n-2,-1,-2):
        M=(n-m)//2;a=tuple(_active(n,d,m));yield from a
        # t register temporarily becomes suffix degree L; local degree d0.
        sub=tuple(_add_const(n,d,t,m//2));yield from sub[::-1]
        yield from _search(n,d,tuple(range(m,m+M)),k,(active,))
        yield from _inc(n,d,k,0,(active,))
        for L in range(1,M+1):
            for dd in range(1,L+1):
                p,z=eq(t,L);pp,zz=eq(k,dd)
                s=tuple(_mc(n,d,(active,)+p+pp,z+zz,sel));yield from s
                yield from _route(n,d,m,enter_swaps(M,L,dd),sel,h)
                yield from s[::-1]
        # Replace d0 with k=L-d0, making the range predicate cheap.
        for q in k:yield 'CX',(active,q)
        yield from _add_reg(n,d,k,t,(active,))
        yield from _inc(n,d,k,0,(active,))
        c=_word(d,m);inv=tuple(clean_inverse(d,c,ci,tuple(range(base+d,base+d+clean_inverse_scratch(d)))))
        yield from inv
        for j in range(M):yield from _scale(n,d,_word(d,m+M+j),ci,c,temp,active,h)
        # One masked rank-one source for all target offsets r.
        for sidx in range(1,M):
            cond=tuple(_leq(n,d,k,sidx,sel,active));yield from cond
            source=_word(d,m+M+sidx)
            copy=tuple(('CCX',(sel,x,y)) for x,y in zip(source,temp))
            yield from copy
            for r in range(1,sidx+1):yield from _mul(temp,_word(d,m+r),_word(d,m+M+sidx-r),d)
            yield from copy[::-1];yield from cond[::-1]
        # Monic leading term (virtual B[L]=1); after all stored B sources used.
        for L in range(1,M+1):
            p,z=eq(t,L);s=tuple(_mc(n,d,(active,)+p,z,sel));yield from s
            for r in range(1,min(L,M-1)+1):
                yield from _controlled_all(_xor(_word(d,m+r),_word(d,m+M+L-r)),sel,h)
            yield from s[::-1]
        for r in range(1,M):yield from _scale(n,d,_word(d,m+r),c,ci,temp,active,h)
        yield from inv[::-1]
        # Reverse [c,Q_k-1,...,Q0] to [Q0,...,Q_k-1,c].
        for value in range(M):
            p,z=eq(k,value);s=tuple(_mc(n,d,(active,)+p,z,sel));yield from s
            for r in range((value+1)//2):
                yield from _controlled_all(_swap(_word(d,m+r),_word(d,m+value-r)),sel,h)
            yield from s[::-1]
        # Clear local k by highest nonzero in fixed-size P bank; any high
        # zero padding is part of the mathematical representation.
        addr=tuple(range(base,base+M.bit_length()))
        sr=tuple(_search(n,d,tuple(range(m+M-1,m-1,-1)),addr,(active,)));yield from sr
        for value in range(M):
            p,z=eq(addr,M-1-value)
            for i,q in enumerate(k):
                if value>>i&1:yield from _mc(n,d,(active,)+p,z,q)
        yield from sr[::-1]
        for L in range(1,M+1):
            p,z=eq(t,L);s=tuple(_mc(n,d,(active,)+p,z,sel));yield from s
            yield from _route(n,d,m,merge_swaps(M,L),sel,h)
            yield from s[::-1]
        yield from sub;yield from a[::-1]

def oracle(n,d,masks,incremental=True):
    if n*d>96 or n>12:raise ValueError('bounded emission; layout is available for large n')
    tr=tuple(transcript(n,d));td=tuple(total_degree(n,d));pa=tuple(shared_packed(n,d));p=tuple(pad(n,d))
    yield from tr;yield from td;yield from pa;yield from p
    yield from scan_gates(n,d,n//2,masks,incremental)
    yield from p[::-1];yield from pa[::-1];yield from td[::-1];yield from tr[::-1]

def counts(n,d,masks,incremental=True):
    """Exact static CCX count of the routed gate family; no full netlist."""
    from .r41_series_gates import scaled_counts,product_template
    from .r42_clean_inverse import clean_inverse_gates
    from .r42_packed_bank import scan_counts
    from .r42_dynamic_bank import padding_swaps
    B,k,t,a,s,h,width=layout(n,d);bits=len(t);N=n//2;maximum=0
    def mc(c):
        nonlocal maximum
        maximum=max(maximum,c)
        if c>=3 and width-c-1<c-2:raise ValueError('dirty width bound')
        return ccx_mcx(c)
    def first(gap,k=1):return mc(k+gap*d)+mc(k+(gap+1)*d)
    @lru_cache(None)
    def search(L,control):
        bts=L.bit_length();c=0
        for b in range(bts-1,-1,-1):
            for prefix in range(1<<(bts-b-1)):
                lo=prefix<<(b+1);hi=lo+(1<<b)
                if lo<=L<hi:continue
                c+=mc(control+bts-b-1+d*max(0,min(hi,L)-lo))
        return c
    @lru_cache(None)
    def bc(limit):
        return sum(2*search(limit-i,0)+(limit-i)*mc(1+(limit-i).bit_length()) for i in range(limit))
    def inc(bit,ctrl):
        return mc(ctrl)+sum(mc(ctrl+j-bit) for j in range(bit+1,bits))
    def addconst(v,ctrl=0):return sum(inc(j,ctrl) for j in range(bits) if v>>j&1)
    def leq(v):return mc(1+bits)+sum(mc(1+bits-i) for i in range(bits) if v>>i&1)
    inverse=sum(o=='CCX' for o,q in clean_inverse_gates(d));product=sum(o=='CCX' for o,*q in product_template(d))
    tsel=tar=0
    for j in range(n-1):
        tsel+=2*(2*bc(j//2)+sum(first(j-2*i) for i in range(j//2+1) if 2*(j-i+1)<=n))
        tar+=2*inverse+2*d+product*scaled_counts(n,d,j)['field_products']
    td=2*bc(N)+sum(r.bit_count()*mc(1+N-r) for r in range(1,N+1))
    psel=proute=par=0
    for m in range(n-2,-1,-2):
        M=(n-m)//2
        psel+=2*(2*bc(m//2)+M*mc(bits+1))+2*addconst(m//2)+search(M,1)+inc(0,1)
        for L in range(1,M+1):
            for dd in range(1,L+1):
                psel+=2*mc(1+2*bits);proute+=d*len(enter_swaps(M,L,dd))
        psel+=sum(inc(j,2) for j in range(bits))+inc(0,1)
        par+=2*inverse+6*product*(2*M-1)
        for sidx in range(1,M):
            psel+=2*leq(sidx);par+=2*d+product*sidx
        for L in range(1,M+1):
            psel+=2*mc(1+bits);par+=d*min(L,M-1)
        for value in range(M):
            psel+=2*mc(1+bits);proute+=d*((value+1)//2)
        psel+=2*search(M,1)+sum(value.bit_count()*mc(1+M.bit_length()) for value in range(M))
        for L in range(1,M+1):
            psel+=2*mc(1+bits);proute+=d*len(merge_swaps(M,L))
    padding=sum(2*mc(bits)+d*len(padding_swaps(n,t)) for t in range(1,N))
    scan=scan_counts(n,d,N,masks,incremental).get('CCX',0)
    return dict(width=width,max_conjunction_controls=maximum,transcript_selector=2*tsel,transcript_arithmetic=2*tar,total_degree=2*td,packed_selector=2*psel,packed_routing=2*proute,packed_arithmetic=2*par,padding=2*padding,scan=scan,total_CCX=2*(tsel+tar+td+psel+proute+par+padding)+scan)
