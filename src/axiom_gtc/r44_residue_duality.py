"""Global polynomial-residue channel dual to local Chien root evaluation.

Let beta(x) be the field element dual to each binary phase mask and
F(x)=beta(x)/x over nonzero field elements. Then
 sum_j e_j beta(x_j) = [x^(t-1)] (P F mod Q),
because for monic simple-root Q, interpolation leading coefficient is
sum G(x_j)/Q'(x_j). Pad P,Q by (x+1)^(M-t) (not x^(M-t)); the quotient
remainder gains the same factor, so its top coefficient is invariant and
the padded Q has a nonzero constant on every valid syndrome. Fixed
monic multiplication by x mod Q is now reversible for every weight.
This is a low-degree/sparse-mask portfolio, not a random-mask shortcut.
"""
from functools import lru_cache
from collections import Counter
from .r41_series_transcript import Field
from .r44_dual_reciprocal import field
from .r41_series_gates import _word
from .r42_syndrome_character import dual_tables,trace
from .r42_packed_bank import _mul,_swap,_xor,_addconst
from .r42_clean_inverse import clean_inverse,clean_inverse_scratch
from .r43_bidirectional_bank import layout,mc,_route,_prefixes
from .r42_dynamic_bank import eq,_controlled_all,ccx_mcx

def _fft(f,a,root):
    N=len(a)
    if N==1:return list(a)
    radix=next((p for p in (3,5,7,13) if N%p==0),N)
    m=N//radix;sub=[_fft(f,a[i::radix],f.power(root,radix)) for i in range(radix)]
    out=[];tw=1
    for k in range(N):
        v=0;z=1
        for i in range(radix):v^=f.mul(sub[i][k%m],z);z=f.mul(z,tw)
        out.append(v);tw=f.mul(tw,root)
    return out

def mask_polynomial(masks,d):
    f=field(d);fw,rv=dual_tables(d)
    if len(masks)!=f.order:raise ValueError('mask count')
    a=[f.mul(rv[m],f.inv(f.anti[j])) for j,m in enumerate(masks)]
    p=_fft(f,a,f.inv(f.primitive))
    while len(p)>1 and not p[-1]:p.pop()
    return tuple(p)

def polynomial_masks(coeff,d):
    f=field(d);fw,_=dual_tables(d)
    p=list(coeff)+[0]*(f.order-len(coeff))
    if len(p)!=f.order:raise ValueError('polynomial degree')
    a=_fft(f,p,f.primitive)
    return tuple(fw[f.mul(a[j],f.anti[j])] for j in range(f.order))

def _times_x(a,Q,f):
    top=a[-1]
    return [f.mul(top,Q[0])]+[a[i-1]^f.mul(top,Q[i]) for i in range(1,len(a))]

def global_phase(P,Q,coeff,d):
    f=field(d)
    if len(P)!=len(Q) or not Q[0]:raise ValueError('monic bank and nonzero constant')
    p=list(P);z=0
    for j,c in enumerate(coeff):
        if j:p=_times_x(p,Q,f)
        z^=f.mul(c,p[-1])
    return trace(z,f)

def regularize_words(P,Q,M,f):
    P=list(P);Q=list(Q)
    while len(P)<M:
        t=len(P);P=[0]+P;Q=[0]+Q
        for i in range(t):P[i]^=P[i+1];Q[i]^=Q[i+1]
        Q[-1]^=1
    return P,Q

def _pad_swaps(n,t):
    M=n//2;desired=list(range(t))+list(range(2*t,2*t+M-t))+list(range(t,2*t))+list(range(2*t+M-t,n))
    labels=list(range(n));out=[]
    for i,x in enumerate(desired):
        j=labels.index(x)
        if i!=j:out.append((i,j));labels[i],labels[j]=labels[j],labels[i]
    return tuple(out)

def regularized_pad(n,d):
    r,k,t,a,s,h,w=layout(n,d);M=n//2
    for value in range(M):
        p,z=eq(t,value);sel=tuple(mc(n,d,p,z,s));yield from sel
        yield from _route(n,d,0,_pad_swaps(n,value),s,h);yield from sel[::-1]
    for i in range(M):
        # If t<=i, multiply the currently degree-i pair by x+1.
        sel=tuple(g for b,v in _prefixes(0,i,len(t)) for g in mc(n,d,*eq(t[b:],v),s))
        yield from sel
        for j in range(i-1,-1,-1):
            yield from _controlled_all(_xor(_word(d,j),_word(d,j+1)),s,h)
            yield from _controlled_all(_xor(_word(d,M+j),_word(d,M+j+1)),s,h)
        yield 'CX',(s,_word(d,M+i)[0])
        yield from sel[::-1]

def _shift(n,d,shared=False):
    M=n//2;base=n*d;p=[_word(d,i) for i in range(M)];q=[_word(d,M+i) for i in range(M)]
    ci=tuple(range(base,base+d));tmp=tuple(range(base+d,base+2*d))
    inv=tuple(clean_inverse(d,q[0],ci,tmp[:clean_inverse_scratch(d)]));
    if not shared:yield from inv
    top=p[-1]
    for i in range(M-1):yield from _mul(top,q[i+1],p[i],d)
    yield from _mul(top,q[0],tmp,d);yield from _swap(top,tmp);yield from _mul(top,ci,tmp,d)
    if not shared:yield from inv[::-1]
    for i in range(M-1,0,-1):yield from _swap(p[i],p[i-1])

def phase_gates(n,d,coeff):
    M=n//2;fw,_=dual_tables(d);p=_word(d,M-1)
    base=n*d;ci=tuple(range(base,base+d));tmp=tuple(range(base+d,base+2*d));inv=tuple(clean_inverse(d,_word(d,M),ci,tmp[:clean_inverse_scratch(d)]));yield from inv
    shift=tuple(_shift(n,d,True))
    for j,c in enumerate(coeff):
        if j:yield from shift
        for i,q in enumerate(p):
            if fw[c]>>i&1:yield 'Z',(q,)
    for _ in range(len(coeff)-1):yield from shift[::-1]
    yield from inv[::-1]

def oracle(n,d,coeff):
    if n*d>96 or n>12:raise ValueError('bounded emission')
    from .r43_bidirectional_bank import transcript,packed
    tr=tuple(transcript(n,d));pa=tuple(packed(n,d));p=tuple(regularized_pad(n,d))
    yield from tr;yield from pa;yield from p;yield from phase_gates(n,d,coeff);yield from p[::-1];yield from pa[::-1];yield from tr[::-1]

def simulate_signed_z(x,gates):
    phase=0
    for op,q in gates:
        if op=='X':x^=1<<q[0]
        elif op=='CX':a,b=q;x^=((x>>a)&1)<<b
        elif op=='CCX':a,b,c=q;x^=(((x>>a)&(x>>b))&1)<<c
        elif op=='SWAP':a,b=q;x^=(((x>>a)^(x>>b))&1)*((1<<a)|(1<<b))
        elif op=='CZ':a,b=q;phase^=((x>>a)&(x>>b))&1
        elif op=='Z':a,=q;phase^=(x>>a)&1
        else:raise ValueError(op)
    return x,phase

def phase_counts(n,d,coeff):
    from .r41_series_gates import product_template
    from .r42_clean_inverse import clean_inverse_gates
    r=Counter(o for o,q in regularized_pad(n,d))
    phase=Counter(o for o,q in clean_inverse_gates(d));phase=Counter({o:2*v for o,v in phase.items()})
    step=Counter(o for o,q,*_ in product_template(d))
    shift=Counter({o:v*(n//2+1) for o,v in step.items()});shift['SWAP']+=d*(n//2)
    phase.update({o:2*(len(coeff)-1)*v for o,v in shift.items()})
    fw,_=dual_tables(d);phase['Z']=sum(fw[c].bit_count() for c in coeff)
    out=Counter(phase);out.update({o:2*v for o,v in r.items()})
    return dict(pad=dict(r),phase=dict(phase),combined=dict(out))
