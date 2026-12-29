"""Bidirectionally self-delimiting Laurent blocks eliminate prefix parsing.

Forward: [0^(d-1), c, A_desc] is reversed to [A_asc,c,0^(d-1)] after
each reciprocal. The latest live block's rightmost nonzero coefficient c
is at original leading index j+1. Thus the coherent selector for step j
can be erased directly from the *output* cursor and right-delimiter.
Backward: scan potential block starts in descending order; the rightmost
delimiter identifies the preceding degree using end cursor r. After
packing, old end is recoverable from degree P_new; update r in-place;
new r equals the current start iff this step performed a block (except
initial r=t, rejected by t>start). This eliminates all repeated B flags.
"""
from functools import lru_cache
from collections import Counter
from .r41_series_gates import _word,inverse_compute
from .r42_clean_inverse import clean_inverse,clean_inverse_scratch,compact_width
from .r42_packed_bank import _mul,_swap,_xor,scan_gates
from .r42_dynamic_bank import dirty_mcx,eq,_controlled_all,_controlled_product,masked_reciprocal,ccx_mcx,padding_swaps
from .r43_routed_bank import _swaps,merge_swaps,simulate_bitsliced

def layout(n,d):
    base=n*d;bits=(n//2).bit_length();compact=compact_width(n,d)-base;root=inverse_compute(d)[0]-d+2
    r=tuple(range(base+compact,base+compact+bits))
    k0=base+max(compact+bits,root);k=tuple(range(k0,k0+bits))
    t0=max(k0+bits,base+3*d);t=tuple(range(t0,t0+bits))
    a=t0+bits;s=a+1;h=s+1
    return r,k,t,a,s,h,h+1

def mc(n,d,p,z,target):yield from dirty_mcx(p,z,target,layout(n,d)[-1])

def _prefixes(lo,hi,bits):
    while lo<=hi:
        s=0
        while s<bits and lo%(2<<s)==0 and lo+(2<<s)-1<=hi:s+=1
        yield s,lo>>s
        lo+=1<<s

def _inc(n,d,reg,bit,control=()):
    for j in range(len(reg)-1,bit,-1):yield from mc(n,d,tuple(control)+reg[bit:j],(),reg[j])
    yield from mc(n,d,tuple(control),(),reg[bit])

def _add_const(n,d,reg,value,control=()):
    for j in range(len(reg)):
        if value>>j&1:yield from _inc(n,d,reg,j,control)

def _add_reg(n,d,dst,src,control=()):
    for j,q in enumerate(src):yield from _inc(n,d,dst,j,tuple(control)+(q,))

def _nz(n,d,word,tail,target,p=(),z=()):
    """XOR nonzero designated word AND all tail/gap words zero."""
    zeros=tuple(q for j in tail for q in _word(d,j))
    yield from mc(n,d,p,tuple(z)+zeros,target)
    yield from mc(n,d,p,tuple(z)+zeros+_word(d,word),target)

def _route(n,d,m,swaps,flag,h):
    for i,j in swaps:yield from _controlled_all(_swap(_word(d,m+i),_word(d,m+j)),flag,h)

def transcript(n,d):
    r,k,t,a,s,h,w=layout(n,d);bits=len(t);N=n//2
    for j in range(n-1):
        lo=max(0,j+1-N);hi=j//2
        for b,v in _prefixes(lo,hi,bits):
            p,z=eq(t[b:],v);yield from _nz(n,d,j,(),s,p,z)
        yield from masked_reciprocal(n,d,j,s)
        # Reverse just the selected polynomial quotient block. c moves to
        # j+1; preceding gaps become trailing gaps. Future suffix untouched.
        for i in range(lo,hi+1):
            dd=j-2*i+1;p,z=eq(t,i)
            sel=tuple(mc(n,d,(s,)+p,z,a));yield from sel
            for v in range(dd):yield from _controlled_all(_swap(_word(d,2*i+v),_word(d,2*i+2*dd-1-v)),a,h)
            yield from sel[::-1]
        for q in t:yield 'CX',(s,q)
        yield from _add_const(n,d,t,j+2,(s,))
        # Rightmost nonzero of current processed prefix is c at j+1 iff
        # this step performed a quotient. Its new end is 2*t.
        for e in range((j+3)//2,min(j+1,N)+1):
            p,z=eq(t,e)
            yield from _nz(n,d,j+1,range(j+2,2*e),s,p,z)

@lru_cache(None)
def enter_swaps(M,L,dd):
    k=L-dd;A=list(range(dd));c=dd;Z=list(range(dd+1,2*dd));P=list(range(2*dd,2*dd+k));Q=list(range(2*dd+k,2*L));tail=list(range(2*L,2*M))
    return _swaps([c]+Q[::-1]+Z+tail[:M-L]+P+A+tail[M-L:])

def _active(n,d,m):
    r,k,t,a,s,h,w=layout(n,d)
    for e in range(m//2+1,n//2+1):
        p,z=eq(r,e);c=e+m//2
        yield from _nz(n,d,c,range(c+1,2*e),a,p,z)

def _leq(n,d,reg,v,target,active):
    p,z=eq(reg,v);yield from mc(n,d,(active,)+p,z,target)
    for i in range(len(reg)):
        if v>>i&1:
            p,z=eq(reg[i+1:],v>>(i+1));yield from mc(n,d,(active,)+p,z+(reg[i],),target)

def _scale(n,d,x,b,e,temp,flag,h):
    yield from _xor(x,temp);yield 'X',(b[0],)
    yield from _controlled_product(x,b,temp,d,flag,h)
    yield 'X',(b[0],);yield from _swap(x,temp);yield from _xor(x,temp);yield 'X',(e[0],)
    yield from _controlled_product(x,e,temp,d,flag,h);yield 'X',(e[0],)

def _search(n,d,words,address,control=()):
    size=len(words);bits=size.bit_length()
    if len(address)<bits:raise ValueError('address capacity')
    for b in range(bits-1,-1,-1):
        for prefix in range(1<<(bits-b-1)):
            lo=prefix<<(b+1);hi=lo+(1<<b)
            if lo<=size<hi:continue
            p,z=eq(address[b+1:bits],prefix)
            zs=tuple(q for j in range(lo,min(hi,size)) for q in _word(d,words[j]))
            yield from mc(n,d,tuple(control)+p,z+zs,address[b])

# Signed pancake factorization of [A,c,Z,P,Q,T1,T2] into
# [c,Qrev,T1,Z,P,A,T2]. Zero segment order does not matter.
# Prefix lengths are affine in L,d0,M, avoiding O(M^2) shape routes.
def flip_formulas(M):
    return ((0,1,0),(2,0,0),(2,-1,-1),(2,0,0),(1,0,M),(0,0,M-1),(1,-1,M))

def _prefix_reverse(n,d,m,length,flag,h):
    for i in range(length//2):
        yield from _controlled_all(_swap(_word(d,m+i),_word(d,m+length-1-i)),flag,h)

def _affine(n,d,addr,t,k,u,v,c):
    yield from _add_const(n,d,addr,c% (1<<len(addr)))
    for coeff,src in ((u,t),(v,k)):
        g=tuple(_add_reg(n,d,addr,src[:len(addr)]))
        for _ in range(abs(coeff)):yield from (g if coeff>0 else g[::-1])

def _route_shapes(n,d,m,M,r,k,t,active,sel,h):
    for L in range(1,M+1):
        for dd in range(1,L+1):
            p,z=eq(t,L);pp,zz=eq(k,dd)
            s=tuple(mc(n,d,(active,)+p+pp,z+zz,sel));yield from s
            yield from _route(n,d,m,enter_swaps(M,L,dd),sel,h)
            yield from s[::-1]

def _route_flips(n,d,m,M,r,k,t,active,sel,h):
    addr=tuple(range(n*d,n*d+(2*M).bit_length()))
    for u,v,c in flip_formulas(M):
        if not u and not v:yield from _prefix_reverse(n,d,m,c,active,h);continue
        g=tuple(_affine(n,d,addr,t,k,u,v,c));yield from g
        values=sorted({u*L+v*dd+c for L in range(1,M+1) for dd in range(1,L+1)})
        for length in values:
            if length<2:continue
            p,z=eq(addr,length);s=tuple(mc(n,d,(active,)+p,z,sel));yield from s
            yield from _prefix_reverse(n,d,m,length,sel,h);yield from s[::-1]
        yield from g[::-1]

def _route_cost(M,d,bits,flip):
    def inc(bit,ctrl,nb):return ccx_mcx(ctrl)+sum(ccx_mcx(ctrl+j-bit) for j in range(bit+1,nb))
    if not flip:
        return sum(2*ccx_mcx(1+2*bits)+d*len(enter_swaps(M,L,dd)) for L in range(1,M+1) for dd in range(1,L+1))
    nb=(2*M).bit_length();cost=0
    for u,v,c in flip_formulas(M):
        if not u and not v:cost+=d*(c//2);continue
        cost+=2*(sum(inc(j,0,nb) for j in range(nb) if (c%(1<<nb))>>j&1)+(abs(u)+abs(v))*sum(inc(j,1,nb) for j in range(min(bits,nb))))
        for length in {u*L+v*dd+c for L in range(1,M+1) for dd in range(1,L+1)}:
            if length>=2:cost+=2*ccx_mcx(1+nb)+d*(length//2)
    return cost

def packed(n,d):
    r,k,t,active,sel,h,w=layout(n,d);base=n*d
    ci=tuple(range(base,base+d));temp=tuple(range(base+d,base+2*d))
    for a,b in zip(t,r):yield 'CX',(a,b)
    for m in range(n-2,-1,-2):
        M=(n-m)//2;yield from _active(n,d,m)
        yield from _add_reg(n,d,k,r,(active,))
        yield from tuple(_add_const(n,d,k,m//2,(active,)))[::-1]
        sub=tuple(_add_const(n,d,t,m//2));yield from sub[::-1]
        route=_route_flips if _route_cost(M,d,len(t),True)<_route_cost(M,d,len(t),False) else _route_shapes
        yield from route(n,d,m,M,r,k,t,active,sel,h)
        # d0 -> k=L-d0.
        for q in k:yield 'CX',(active,q)
        yield from _add_reg(n,d,k,t,(active,))
        yield from _inc(n,d,k,0,(active,))
        c=_word(d,m);inv=tuple(clean_inverse(d,c,ci,tuple(range(base+d,base+d+clean_inverse_scratch(d)))))
        yield from inv
        for j in range(M):yield from _scale(n,d,_word(d,m+M+j),ci,c,temp,active,h)
        for sidx in range(1,M):
            cond=tuple(_leq(n,d,k,sidx,sel,active));yield from cond
            source=_word(d,m+M+sidx)
            copy=tuple(('CCX',(sel,x,y)) for x,y in zip(source,temp))
            yield from copy
            for rr in range(1,sidx+1):yield from _mul(temp,_word(d,m+rr),_word(d,m+M+sidx-rr),d)
            yield from copy[::-1];yield from cond[::-1]
        for L in range(1,M+1):
            p,z=eq(t,L);s=tuple(mc(n,d,(active,)+p,z,sel));yield from s
            for rr in range(1,min(L,M-1)+1):
                yield from _controlled_all(_xor(_word(d,m+rr),_word(d,m+M+L-rr)),sel,h)
            yield from s[::-1]
        for rr in range(1,M):yield from _scale(n,d,_word(d,m+rr),c,ci,temp,active,h)
        yield from inv[::-1]
        for value in range(M):
            p,z=eq(k,value);s=tuple(mc(n,d,(active,)+p,z,sel));yield from s
            for rr in range((value+1)//2):
                yield from _controlled_all(_swap(_word(d,m+rr),_word(d,m+value-rr)),sel,h)
            yield from s[::-1]
        # Old r=t_original-k; with L=t_original-m/2, r+k-L=m/2.
        yield from _add_reg(n,d,r,k,(active,))
        yield from tuple(_add_reg(n,d,r,t,(active,)))[::-1]
        addr=tuple(range(base,base+M.bit_length()))
        sr=tuple(_search(n,d,tuple(range(m+M-1,m-1,-1)),addr,(active,)));yield from sr
        for value in range(M):
            p,z=eq(addr,M-1-value)
            for i,q in enumerate(k):
                if value>>i&1:yield from mc(n,d,(active,)+p,z,q)
        yield from sr[::-1]
        for L in range(1,M+1):
            p,z=eq(t,L);s=tuple(mc(n,d,(active,)+p,z,sel));yield from s
            yield from _route(n,d,m,merge_swaps(M,L),sel,h)
            yield from s[::-1]
        yield from sub
        # Invariant: after step, r==m/2 and t>m/2 iff active. If before step
        # r==m/2 it can only be the initial total-degree boundary.
        p0,z0=eq(r,m//2)
        for v in range(m//2+1,n//2+1):
            p,z=eq(t,v);yield from mc(n,d,p0+p,z0+z,active)

def pad(n,d):
    r,k,t,a,s,h,w=layout(n,d)
    for v in range(1,n//2):
        p,z=eq(t,v);c=tuple(mc(n,d,p,z,s));yield from c
        yield from _route(n,d,0,padding_swaps(n,v),s,h)
        yield from c[::-1]

def oracle(n,d,masks,incremental=True):
    if n*d>96 or n>12:raise ValueError('bounded emission; layout is available for large n')
    tr=tuple(transcript(n,d));pa=tuple(packed(n,d));p=tuple(pad(n,d))
    yield from tr;yield from pa;yield from p;yield from scan_gates(n,d,n//2,masks,incremental)
    yield from p[::-1];yield from pa[::-1];yield from tr[::-1]

def counts(n,d,masks,incremental=True):
    """Exact static CCX count of bidirectional controlled gate family."""
    from .r41_series_gates import scaled_counts,product_template
    from .r42_clean_inverse import clean_inverse_gates
    from .r42_packed_bank import scan_counts
    r,k,t,a,s,h,width=layout(n,d);bits=len(t);N=n//2;maximum=0
    def mc(c):
        nonlocal maximum
        maximum=max(maximum,c)
        if c>=3 and width-c-1<c-2:raise ValueError('dirty width bound')
        return ccx_mcx(c)
    def nz(gap,ctrl):return mc(ctrl+gap*d)+mc(ctrl+(gap+1)*d)
    def inc(bit,ctrl):return mc(ctrl)+sum(mc(ctrl+j-bit) for j in range(bit+1,bits))
    def addconst(v,ctrl=0):return sum(inc(j,ctrl) for j in range(bits) if v>>j&1)
    def leq(v):return mc(1+bits)+sum(mc(1+bits-i) for i in range(bits) if v>>i&1)
    def search(L,control):
        bts=L.bit_length();c=0
        for b in range(bts-1,-1,-1):
            for prefix in range(1<<(bts-b-1)):
                lo=prefix<<(b+1);hi=lo+(1<<b)
                if lo<=L<hi:continue
                c+=mc(control+bts-b-1+d*max(0,min(hi,L)-lo))
        return c
    inv=sum(o=='CCX' for o,q in clean_inverse_gates(d));product=sum(o=='CCX' for o,*q in product_template(d))
    tsel=tar=troute=0
    for j in range(n-1):
        lo=max(0,j+1-N);hi=j//2
        tsel+=sum(nz(0,bits-b) for b,v in _prefixes(lo,hi,bits))
        tar+=2*inv+2*d+product*scaled_counts(n,d,j)['field_products']
        troute+=sum(2*mc(1+bits)+d*(j-2*i+1) for i in range(lo,hi+1))
        tsel+=addconst(j+2,1)
        tsel+=sum(nz(2*e-j-2,bits) for e in range((j+3)//2,min(j+1,N)+1))
    psel=proute=par=0;flips=[]
    for m in range(n-2,-1,-2):
        M=(n-m)//2
        psel+=sum(nz(e-m//2-1,bits) for e in range(m//2+1,N+1))
        psel+=sum(inc(j,2) for j in range(bits))+addconst(m//2,1)+2*addconst(m//2)
        a=_route_cost(M,d,bits,False);b=_route_cost(M,d,bits,True)
        proute+=min(a,b)
        if b<a:flips.append(M)
        psel+=sum(inc(j,2) for j in range(bits))+inc(0,1)
        par+=2*inv+6*product*(2*M-1)
        for sidx in range(1,M):
            psel+=2*leq(sidx);par+=2*d+product*sidx
        for L in range(1,M+1):
            psel+=2*mc(1+bits);par+=d*min(L,M-1)
        for value in range(M):
            psel+=2*mc(1+bits);proute+=d*((value+1)//2)
        psel+=2*sum(inc(j,2) for j in range(bits))
        psel+=2*search(M,1)+sum(value.bit_count()*mc(1+M.bit_length()) for value in range(M))
        for L in range(1,M+1):
            psel+=2*mc(1+bits);proute+=d*len(merge_swaps(M,L))
        psel+=M*mc(2*bits)
    padding=sum(2*mc(bits)+d*len(padding_swaps(n,t)) for t in range(1,N))
    scan=scan_counts(n,d,N,masks,incremental).get('CCX',0)
    return dict(width=width,max_conjunction_controls=maximum,transcript_selector=2*tsel,transcript_routing=2*troute,transcript_arithmetic=2*tar,packed_selector=2*psel,packed_routing=2*proute,packed_arithmetic=2*par,total_degree=0,padding=2*padding,scan=scan,prefix_flip_sizes=flips,total_CCX=2*(tsel+troute+tar+psel+proute+par+padding)+scan)
