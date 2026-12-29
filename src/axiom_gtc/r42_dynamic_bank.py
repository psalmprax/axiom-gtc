"""Polynomial-size coherent control for general Laurent block schedules.

The prefix boundary bits B[r] identify valid starts at word 2r:
 B[0]=1; B[r]=xor_{i<r} B[i]*is_first_nonzero(2i,...,i+r-1).
An XOR is exact because each prefix has at most one predecessor in its
deterministic block chain. Compute/uncompute this register around each
selector, reusing its wires for arithmetic. Borrow dirty data wires for
long conjunctions; a paired ladder cancels all dirty contributions.
Pack in descending boundary order with live total-degree and one-block
degree registers. The latter is erased from the new numerator degree.
This is a constructive gate family; actual materialization is bounded.
"""
from functools import lru_cache
from collections import Counter
from .r41_series_gates import _word,inverse_compute
from .r41_generic_oracle import _controlled
from .r42_packed_bank import block_plan,scan_gates
from .r42_clean_inverse import compact_scaled_reciprocal,compact_packed_gates,compact_width

def layout(n,d):
    if n<2 or n%2:raise ValueError('even word count')
    base=n*d;bits=(n//2).bit_length();work=max(compact_width(n,d)-base,inverse_compute(d)[0]-d+2)
    B=tuple(range(base,base+n//2+1))
    degree=tuple(range(base+work,base+work+bits))
    t0=max(B[-1]+1,degree[-1]+1);total=tuple(range(t0,t0+bits))
    active=t0+bits;sel=active+1;helper=sel+1
    return B,degree,total,active,sel,helper,helper+1

def dirty_mcx(positive,negative,target,width):
    """XOR conjunction into target, restoring arbitrary dirty borrow bits."""
    c=tuple(positive)+tuple(negative)
    if len(set(c))!=len(c) or target in c:raise ValueError('aliased MCX')
    for q in negative:yield 'X',(q,)
    m=len(c)
    if m==0:yield 'X',(target,)
    elif m==1:yield 'CX',(c[0],target)
    elif m==2:yield 'CCX',(*c,target)
    else:
        borrow=[q for q in range(width) if q not in c and q!=target][:m-2]
        if len(borrow)!=m-2:raise ValueError('insufficient dirty borrow')
        ladder=[('CCX',(c[0],c[1],borrow[0]))]
        for j in range(2,m-1):ladder.append(('CCX',(c[j],borrow[j-2],borrow[j-1])))
        end=('CCX',(c[-1],borrow[-1],target))
        yield from ladder;yield end;yield from reversed(ladder)
        yield from ladder[1:];yield end;yield from reversed(ladder[1:])
    for q in negative:yield 'X',(q,)

def eq(reg,value):
    return tuple(q for i,q in enumerate(reg) if value>>i&1),tuple(q for i,q in enumerate(reg) if not(value>>i&1))

def _first(n,d,m,j,target,positive=(),negative=()):
    """Toggle on exactly first nonzero at j, checking zeros from m."""
    width=layout(n,d)[-1];gap=tuple(q for i in range(m,j) for q in _word(d,i))
    yield from dirty_mcx(positive,tuple(negative)+gap,target,width)
    yield from dirty_mcx(positive,tuple(negative)+gap+_word(d,j),target,width)

@lru_cache(None)
def boundaries(n,d,limit):
    B,*_=layout(n,d);out=[('X',(B[0],))]
    for r in range(1,limit+1):
        for i in range(r):out.extend(_first(n,d,2*i,i+r-1,B[r],(B[i],)))
    return tuple(out)

def _transcript_select(n,d,j):
    B,degree,total,active,sel,h,width=layout(n,d)
    flags=boundaries(n,d,j//2)
    yield from flags
    for i in range(j//2+1):
        # Skip impossible incomplete quotient on the valid input domain.
        if 2*(j-i+1)<=n:yield from _first(n,d,2*i,j,sel,(B[i],))
    yield from flags[::-1]

def _controlled_all(gates,flag,h):
    for op,q in gates:
        if op=='CZ':
            a,b=q;yield 'CCX',(flag,a,h);yield 'CZ',(h,b);yield 'CCX',(flag,a,h)
        else:yield from _controlled((op,q),flag,h)

def transcript(n,d):
    B,degree,total,active,sel,h,width=layout(n,d)
    for j in range(n):
        select=tuple(_transcript_select(n,d,j))
        yield from select
        yield from _controlled_all(compact_scaled_reciprocal(n,d,j),sel,h)
        yield from select[::-1]

def total_degree(n,d):
    B,degree,total,active,sel,h,width=layout(n,d);b=boundaries(n,d,n//2)
    yield from b
    for r in range(1,n//2+1):
        for i,q in enumerate(total):
            if r>>i&1:yield from dirty_mcx((B[r],),B[r+1:],q,width)
    yield from b[::-1]

def _active(n,d,m):
    B,degree,total,active,sel,h,width=layout(n,d);b=boundaries(n,d,m//2)
    yield from b
    for t in range(m//2+1,n//2+1):
        p,z=eq(total,t);yield from dirty_mcx((B[m//2],)+p,z,active,width)
    yield from b[::-1]

def packed(n,d):
    B,degree,total,active,sel,h,width=layout(n,d)
    for m in range(n-2,-1,-2):
        a=tuple(_active(n,d,m));yield from a
        # Encode d in a clean register; the first nonzero is preserved until packing.
        for dd in range(1,(n-m)//2+1):
            for i,q in enumerate(degree):
                if dd>>i&1:yield from _first(n,d,m,m+dd-1,q,(active,))
        for t in range(m//2+1,n//2+1):
            for dd in range(1,t-m//2+1):
                k=t-m//2-dd
                p,z=eq(total,t);p2,z2=eq(degree,dd)
                select=tuple(dirty_mcx((active,)+p+p2,z+z2,sel,width));yield from select
                yield from _controlled_all(compact_packed_gates(n,d,ops=block_plan(m,k,dd)),sel,h)
                yield from select[::-1]
        # Erase degree d using deg(P_new)=k (leading nonzero at k).
        # Test reversed numerator suffix: nonzero at k, zeros above it.
        for t in range(m//2+1,n//2+1):
            p,z=eq(total,t);length=t-m//2
            for dd in range(1,length+1):
                k=length-dd;gap=tuple(q for j in range(m+k+1,m+length) for q in _word(d,j))
                for i,q in enumerate(degree):
                    if dd>>i&1:
                        yield from dirty_mcx((active,)+p,z+gap,q,width)
                        yield from dirty_mcx((active,)+p,z+gap+_word(d,m+k),q,width)
        yield from a[::-1]

def oracle(n,d,masks,incremental=True):
    if n*d>96 or n>12:raise ValueError('bounded emission; layout is available for large n')
    B,degree,total,active,sel,h,width=layout(n,d)
    tr=tuple(transcript(n,d));td=tuple(total_degree(n,d));pa=tuple(packed(n,d))
    yield from tr;yield from td;yield from pa
    for t in range(1,n//2+1):
        p,z=eq(total,t);s=tuple(dirty_mcx(p,z,sel,width));yield from s
        yield from _controlled_all(scan_gates(n,d,t,masks,incremental),sel,h)
        yield from s[::-1]
    yield from pa[::-1];yield from td[::-1];yield from tr[::-1]

def simulate_bitsliced(inputs,gates,width):
    """Independent bit-sliced signed truth table simulator; entire bank restored."""
    n=len(inputs);allones=(1<<n)-1;bits=[0]*width;phase=0
    for j,x in enumerate(inputs):
        for i in range(width):
            if x>>i&1:bits[i]|=1<<j
    initial=bits.copy()
    for op,q in gates:
        if op=='X':bits[q[0]]^=allones
        elif op=='CX':a,b=q;bits[b]^=bits[a]
        elif op=='CCX':a,b,c=q;bits[c]^=bits[a]&bits[b]
        elif op=='SWAP':a,b=q;bits[a],bits[b]=bits[b],bits[a]
        elif op=='CZ':a,b=q;phase^=bits[a]&bits[b]
        else:raise ValueError(op)
    return bits==initial,phase

def ccx_mcx(m):
    return 0 if m<2 else 1 if m==2 else 4*m-8

def dynamic_counts(n,d,masks,incremental=True):
    """Exact static CCX count of the emitted gate family, not a practical decoder.
    Counts dirty ladders, all selector branches, arithmetic and phase lowering.
    Includes *every* branch statically, even when inactive for a basis input.
    """
    from .r41_series_gates import scaled_counts,product_template
    from .r42_clean_inverse import clean_inverse_gates
    from .r42_packed_bank import scan_counts
    B,degree,total,active,sel,h,width=layout(n,d);bits=len(total);max_controls=0
    def mc(m):
        nonlocal max_controls
        max_controls=max(max_controls,m)
        if m>=3 and width-m-1<m-2:raise ValueError('dirty width bound')
        return ccx_mcx(m)
    def first(gap,k=1):return mc(k+gap*d)+mc(k+(gap+1)*d)
    @lru_cache(None)
    def bcount(limit):return sum(first(r-i-1) for r in range(1,limit+1) for i in range(r))
    def control(c):return c.get('CX',0)+3*c.get('CCX',0)+c.get('SWAP',0)+2*c.get('CZ',0)
    inv=Counter(o for o,q in clean_inverse_gates(d));old=Counter(o for o,*q in inverse_compute(d)[1])
    delta={o:inv[o]-old[o] for o in set(inv)|set(old)}
    tsel=0;tar=0
    for j in range(n):
        tsel+=2*(2*bcount(j//2)+sum(first(j-2*i) for i in range(j//2+1) if 2*(j-i+1)<=n))
        g=Counter(scaled_counts(n,d,j)['gates']);g.update({o:2*v for o,v in delta.items()})
        tar+=control(g)
    td=sum(r.bit_count()*mc(1+n//2-r) for r in range(1,n//2+1))+2*bcount(n//2)
    psel=0;par=0;product=Counter(o for o,*_ in product_template(d))
    for m in range(n-2,-1,-2):
        psel+=2*(2*bcount(m//2)+(n//2-m//2)*mc(bits+1))
        psel+=sum(dd.bit_count()*first(dd-1) for dd in range(1,(n-m)//2+1))
        for t in range(m//2+1,n//2+1):
            length=t-m//2
            for dd in range(1,length+1):
                k=length-dd;psel+=2*mc(1+2*bits)
                ops=Counter(op for op,*_ in block_plan(m,k,dd));g=Counter()
                g.update({o:v*(ops['BEGIN']+ops['END']) for o,v in inv.items()})
                g.update({o:v*(2*(ops['DIV']+ops['SCALE'])+ops['MUL_XOR']) for o,v in product.items()})
                g['SWAP']+=d*(ops['DIV']+ops['SCALE']+ops['SWAP']);g['CX']+=d*ops['XOR']
                par+=control(g)
                psel+=dd.bit_count()*first(dd-1,1+bits)
    scan=0
    for t in range(1,n//2+1):
        scan+=2*mc(bits)+control(scan_counts(n,d,t,masks,incremental))
    return dict(width=width,max_conjunction_controls=max_controls,transcript_selector=2*tsel,transcript_arithmetic=2*tar,total_degree=2*td,packed_selector=2*psel,packed_arithmetic=2*par,scan=scan,total_CCX=2*(tsel+tar+td+psel+par)+scan)

def _controlled_product(a,b,c,d,flag,h):
    from .r42_packed_bank import _mul
    # In each rank-one product term the unconditioned linear frame is
    # conjugated around the selected nonlinear operation. False -> identity.
    for op,q in _mul(a,b,c,d):
        if op=='CCX':yield from _controlled((op,q),flag,h)
        else:yield op,q

def masked_reciprocal(n,d,start,flag):
    from .r42_clean_inverse import clean_inverse,clean_inverse_scratch
    from .r42_packed_bank import _mul
    base=n*d;x=_word(d,start);ci=tuple(range(base,base+d));masked=tuple(range(base+d,base+2*d));temp=tuple(range(base+2*d,base+3*d))
    inv=tuple(clean_inverse(d,x,ci,tuple(range(base+d,base+d+clean_inverse_scratch(d)))))
    yield from inv
    copy=tuple(('CCX',(flag,a,b)) for a,b in zip(ci,masked));yield from copy
    for k in range(1,n-start):
        b=_word(d,start+k);yield from _mul(b,masked,temp,d)
        for j in range(2*k+1,n-start):yield from _mul(temp,_word(d,start+j-k),_word(d,start+j),d)
        yield from _mul(b,masked,temp,d)
    for k in range(n-start-1,0,-1):
        b=_word(d,start+k);yield from _mul(b,masked,temp,d)
        for j in range(2*k,n-start):yield from _mul(temp,_word(d,start+j-k),_word(d,start+j),d)
        yield from _mul(b,masked,temp,d)
    yield from copy[::-1];yield from inv[::-1]

def fast_transcript(n,d):
    B,degree,total,active,sel,h,width=layout(n,d)
    for j in range(n-1):
        select=tuple(_transcript_select(n,d,j));yield from select
        yield from masked_reciprocal(n,d,j,sel)
        yield from select[::-1]

def fast_packed_block(n,d,m,k,dd,flag,h):
    from .r42_clean_inverse import clean_inverse,clean_inverse_scratch
    from .r42_packed_bank import _xor,_swap
    base=n*d;ci=tuple(range(base,base+d));temp=tuple(range(base+d,base+2*d));word=lambda i:_word(d,i)
    inv=None
    for op,*q in block_plan(m,k,dd):
        if op=='BEGIN':
            inv=tuple(clean_inverse(d,word(q[0]),ci,tuple(range(base+d,base+d+clean_inverse_scratch(d)))))
            yield from inv
        elif op=='END':yield from inv[::-1]
        elif op in ('DIV','SCALE'):
            i,c=q;a=word(i);c=word(c);b,e=(ci,c) if op=='DIV' else (c,ci)
            # If inactive, both multiply deltas vanish, and copy/swap/clear
            # performs identity. If active, scale by b and clean with b^-1.
            yield from _xor(a,temp)
            yield 'X',(b[0],);yield from _controlled_product(a,b,temp,d,flag,h);yield 'X',(b[0],)
            yield from _swap(a,temp)
            yield from _xor(a,temp)
            yield 'X',(e[0],);yield from _controlled_product(a,e,temp,d,flag,h);yield 'X',(e[0],)
        elif op=='MUL_XOR':
            i,j,t=q;yield from _controlled_product(word(i),word(j),word(t),d,flag,h)
        elif op=='XOR':
            i,j=q;yield from _controlled_all(_xor(word(i),word(j)),flag,h)
        elif op=='SWAP':
            i,j=q;yield from _controlled_all(_swap(word(i),word(j)),flag,h)
        else:raise ValueError(op)

# Share exact selection and cleanup logic with the baseline dynamic bank.
def fast_packed(n,d):
    B,degree,total,active,sel,h,width=layout(n,d)
    for m in range(n-2,-1,-2):
        a=tuple(_active(n,d,m));yield from a
        for dd in range(1,(n-m)//2+1):
            for i,q in enumerate(degree):
                if dd>>i&1:yield from _first(n,d,m,m+dd-1,q,(active,))
        for t in range(m//2+1,n//2+1):
            for dd in range(1,t-m//2+1):
                k=t-m//2-dd
                p,z=eq(total,t);p2,z2=eq(degree,dd)
                select=tuple(dirty_mcx((active,)+p+p2,z+z2,sel,width));yield from select
                yield from fast_packed_block(n,d,m,k,dd,sel,h)
                yield from select[::-1]
        for t in range(m//2+1,n//2+1):
            p,z=eq(total,t);length=t-m//2
            for dd in range(1,length+1):
                k=length-dd;gap=tuple(q for j in range(m+k+1,m+length) for q in _word(d,j))
                for i,q in enumerate(degree):
                    if dd>>i&1:
                        yield from dirty_mcx((active,)+p,z+gap,q,width)
                        yield from dirty_mcx((active,)+p,z+gap+_word(d,m+k),q,width)
        yield from a[::-1]

def padding_swaps(n,t):
    k=n//2-t
    desired=list(range(2*t,2*t+k))+list(range(t))+list(range(2*t+k,n))+list(range(t,2*t))
    labels=list(range(n));out=[]
    for i,x in enumerate(desired):
        j=labels.index(x)
        if i!=j:out.append((i,j));labels[i],labels[j]=labels[j],labels[i]
    return tuple(out)

def pad(n,d):
    from .r42_packed_bank import _swap
    B,degree,total,active,sel,h,width=layout(n,d)
    for t in range(1,n//2):
        p,z=eq(total,t);s=tuple(dirty_mcx(p,z,sel,width));yield from s
        for a,b in padding_swaps(n,t):yield from _controlled_all(_swap(_word(d,a),_word(d,b)),sel,h)
        yield from s[::-1]

def fast_oracle(n,d,masks,incremental=True):
    if n*d>96 or n>12:raise ValueError('bounded emission; layout is available for large n')
    B,degree,total,active,sel,h,width=layout(n,d)
    tr=tuple(fast_transcript(n,d));td=tuple(total_degree(n,d));pa=tuple(fast_packed(n,d));p=tuple(pad(n,d))
    yield from tr;yield from td;yield from pa;yield from p
    yield from scan_gates(n,d,n//2,masks,incremental)
    yield from p[::-1];yield from pa[::-1];yield from td[::-1];yield from tr[::-1]

def fast_counts(n,d,masks,incremental=True):
    """Same exact static accounting; masks only reciprocal scalar, rank terms,
    and word swaps, not entire linear frames. One padded full-degree scan."""
    from .r41_series_gates import scaled_counts,product_template
    from .r42_clean_inverse import clean_inverse_gates
    from .r42_packed_bank import scan_counts
    B,degree,total,active,sel,h,width=layout(n,d);bits=len(total);max_controls=0
    def mc(m):
        nonlocal max_controls
        max_controls=max(max_controls,m)
        if m>=3 and width-m-1<m-2:raise ValueError('dirty width bound')
        return ccx_mcx(m)
    def first(gap,k=1):return mc(k+gap*d)+mc(k+(gap+1)*d)
    @lru_cache(None)
    def bcount(limit):return sum(first(r-i-1) for r in range(1,limit+1) for i in range(r))
    inv=sum(o=='CCX' for o,q in clean_inverse_gates(d));product=sum(o=='CCX' for o,*q in product_template(d))
    tsel=0;tar=0
    for j in range(n-1):
        tsel+=2*(2*bcount(j//2)+sum(first(j-2*i) for i in range(j//2+1) if 2*(j-i+1)<=n))
        tar+=2*inv+2*d+product*scaled_counts(n,d,j)['field_products']
    td=sum(r.bit_count()*mc(1+n//2-r) for r in range(1,n//2+1))+2*bcount(n//2)
    psel=0;par=0
    for m in range(n-2,-1,-2):
        psel+=2*(2*bcount(m//2)+(n//2-m//2)*mc(bits+1))
        psel+=sum(dd.bit_count()*first(dd-1) for dd in range(1,(n-m)//2+1))
        for t in range(m//2+1,n//2+1):
            length=t-m//2
            for dd in range(1,length+1):
                k=length-dd;psel+=2*mc(1+2*bits)
                ops=Counter(op for op,*_ in block_plan(m,k,dd))
                par+=inv*(ops['BEGIN']+ops['END'])+3*product*(2*(ops['DIV']+ops['SCALE'])+ops['MUL_XOR'])+d*(ops['XOR']+ops['SWAP'])
                psel+=dd.bit_count()*first(dd-1,1+bits)
    padding=sum(2*mc(bits)+d*len(padding_swaps(n,t)) for t in range(1,n//2))
    scan=scan_counts(n,d,n//2,masks,incremental).get('CCX',0)
    return dict(width=width,max_conjunction_controls=max_controls,transcript_selector=2*tsel,transcript_arithmetic=2*tar,total_degree=2*td,packed_selector=2*psel,packed_arithmetic=2*par,padding=2*padding,scan=scan,total_CCX=2*(tsel+tar+td+psel+par+padding)+scan)
