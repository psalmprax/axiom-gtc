"""Reversible cursor retained across fixed-size transcript chunks.

r is half of the next reachable boundary. At word j, the valid-input
invariant says all scanned words since boundary 2r were zero; select iff
r<=j//2 and a[j]!=0 (with valid end). Selected new r=j+1-r, reversible
while one selector bit is kept. At a chunk end derive selector bits from
adjacent prefix boundaries and the current cursor, erase them, and reuse
their wires. End cursor is the total degree; no separate degree scan.
"""
from functools import lru_cache
from .r43_routed_bank import layout,_mc,_search,_first,_add_const
from .r42_dynamic_bank import eq,masked_reciprocal,ccx_mcx

def _prefixes(lo,hi,bits):
    """Disjoint aligned intervals representing inclusive range."""
    while lo<=hi:
        s=0
        while s<bits and lo%(2<<(s))==0 and lo+(2<<s)-1<=hi:s+=1
        yield s,lo>>s
        lo+=1<<s

def _cursor_regs(n,d):
    B,k,t,a,s,h,w=layout(n,d);base=n*d
    free=iter(i for i in range(base+3*d,w) if i not in t)
    return tuple(i if i>=base+3*d else next(free) for i in t)

def _history(n,d,length):
    B,k,t,a,s,h,w=layout(n,d);base=n*d
    free=tuple(i for i in range(base+3*d,w) if i not in _cursor_regs(n,d))
    if length>len(free):raise ValueError('history capacity')
    return free[:length]

def _select(n,d,j,flag):
    B,k,t,a,s,h,w=layout(n,d)
    t=_cursor_regs(n,d);lo=max(0,j+1-n//2);hi=j//2
    for b,v in _prefixes(lo,hi,len(t)):
        p,z=eq(t[b:],v)
        yield from _first(n,d,j,j,flag,p,z)

def _update(n,d,j,flag):
    B,k,t,a,s,h,w=layout(n,d)
    t=_cursor_regs(n,d)
    for q in t:yield 'CX',(flag,q)
    yield from _add_const(n,d,t,j+2,(flag,))

@lru_cache(None)
def _cleanup_boundaries(n,d,limit,history):
    B,k,t,a,s,h,w=layout(n,d);used=set(B[:limit+1])|set(_cursor_regs(n,d))|set(history)
    addr=tuple(i for i in range(n*d,w) if i not in used)[:(n//2).bit_length()]
    out=[('X',(B[0],))]
    for i in range(limit):
        words=tuple(range(2*i,i+limit));bits=len(words).bit_length()
        if bits<=len(addr):
            sr=tuple(_search(n,d,words,addr[:bits]));out.extend(sr)
            for r in range(i+1,limit+1):
                p,z=eq(addr[:bits],r-i-1)
                out.extend(_mc(n,d,(B[i],)+p,z,B[r]))
            out.extend(sr[::-1])
        else:
            for r in range(i+1,limit+1):out.extend(_first(n,d,2*i,i+r-1,B[r],(B[i],)))
    return tuple(out)

def _cleanup(n,d,start,end,hist):
    B,k,t,a,s,h,w=layout(n,d);t=_cursor_regs(n,d);limit=end//2
    b=_cleanup_boundaries(n,d,limit,hist);yield from b
    for j,flag in zip(range(start,end+1),hist):
        for i in range(j//2+1):
            r=j-i+1
            if r>n//2:continue
            if r<=limit:
                yield from _mc(n,d,(B[i],B[r]),B[i+1:r],flag)
            else:
                p,z=eq(t,r);yield from _mc(n,d,(B[i],)+p,z+B[i+1:limit+1],flag)
    yield from b[::-1]

def _search_ccx(L,d,ctrl=0):
    bits=L.bit_length();c=0
    for b in range(bits-1,-1,-1):
        for prefix in range(1<<(bits-b-1)):
            lo=prefix<<(b+1);hi=lo+(1<<b)
            if lo<=L<hi:continue
            c+=ccx_mcx(ctrl+bits-b-1+d*max(0,min(hi,L)-lo))
    return c

@lru_cache(None)
def cleanup_counts(n,d,start,end):
    B,k,t,a,s,h,w=layout(n,d);t=_cursor_regs(n,d);limit=end//2;hist=_history(n,d,end-start+1)
    addr=w-n*d-(limit+1)-len(t)-len(hist)
    c=0
    for i in range(limit):
        L=limit-i;bits=L.bit_length()
        if bits<=addr:
            c+=2*_search_ccx(L,d)+L*ccx_mcx(1+bits)
        else:
            c+=sum(ccx_mcx(1+d*g)+ccx_mcx(1+d*(g+1)) for g in range(L))
    c*=2
    for j in range(start,end+1):
        for i in range(j//2+1):
            r=j-i+1
            if r>n//2:continue
            if r<=limit:c+=ccx_mcx(2+r-i-1)
            else:c+=ccx_mcx(1+len(t)+limit-i)
    return c

@lru_cache(None)
def partition(n,d):
    B,k,t,a,s,h,w=layout(n,d)
    cap=len(tuple(i for i in range(n*d+3*d,w) if i not in _cursor_regs(n,d)))
    dp=[(0,())]+[(10**100,())]*(n-1)
    for end in range(n-1):
        for start in range(max(0,end-cap+1),end+1):
            cost=dp[start][0]+cleanup_counts(n,d,start,end)
            if cost<dp[end+1][0]:dp[end+1]=(cost,dp[start][1]+((start,end),))
    return dp[-1]

def transcript(n,d):
    """Map syndrome to Laurent transcript, total degree left in t register."""
    for start,end in partition(n,d)[1]:
        hist=_history(n,d,end-start+1)
        for j,flag in zip(range(start,end+1),hist):
            yield from _select(n,d,j,flag)
            yield from masked_reciprocal(n,d,j,flag)
            yield from _update(n,d,j,flag)
        yield from _cleanup(n,d,start,end,hist)
    B,k,t,a,s,h,w=layout(n,d)
    for old,new in zip(_cursor_regs(n,d),t):
        if old!=new:yield 'SWAP',(old,new)

def extra_count(n,d):
    # Cursor selectors, updates, and cleanup, one forward pass.
    B,k,t,a,s,h,w=layout(n,d);bits=len(t);c=partition(n,d)[0]
    for j in range(n-1):
        t=_cursor_regs(n,d);lo=max(0,j+1-n//2);hi=j//2
        for b,v in _prefixes(lo,hi,bits):c+=ccx_mcx(bits-b)+ccx_mcx(bits-b+d)
        for bit in range(bits):
            if (j+2)>>bit&1:
                c+=ccx_mcx(1)+sum(ccx_mcx(1+q-bit) for q in range(bit+1,bits))
    return c
