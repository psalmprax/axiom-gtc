"""Context-dependent 24-bit projective head coding.

For finite input y, the invertible projective transformation at a node
excludes exactly one projective output: the image of input infinity.
When this excluded symbol is finite, reuse it as the infinity encoding.
When it is infinity, ordinary 24-bit finite heads suffice. Prior decoded
heads determine the excluded symbol; no flags need be retained in the
word-level code. Computing excluded symbols coherently remains a prerequisite.
"""
from .r45_projective import F,kmul,kinv,head_at,kappa,extract
from .r46_zerochart import measured_selector

def excluded_head(previous,i):
    if len(previous)!=i:raise ValueError('prefix length')
    n,d=1,0
    for j,h in enumerate(previous):
        n,d=kmul(d^kmul(head_at(h,j,i),n),F.inv(kappa(i)^kappa(j))),n
    if not (n or d):raise ValueError('singular chart')
    return None if not n else kmul(d,kinv(n))

def encode(heads,flags):
    if len(heads)!=len(flags):raise ValueError('head/flag length')
    enc=[];missing=[]
    for i,(h,f) in enumerate(zip(heads,flags)):
        z=excluded_head(heads[:i],i);missing.append(z)
        if f:
            if h or z is None:raise ValueError('impossible infinity')
            enc.append(z)
        else:
            if not 0<=h<1<<24 or h==z:raise ValueError('excluded finite head')
            enc.append(h)
    return enc,missing

def decode(encoded):
    heads=[];flags=[];missing=[]
    for i,h in enumerate(encoded):
        if not 0<=h<1<<24:raise ValueError('encoded head width')
        z=excluded_head(heads,i);f=z is not None and h==z
        heads.append(0 if f else h);flags.append(f);missing.append(z)
    return heads,flags,missing

def inverse_extract(heads,carry,flags):
    """Independent inverse of the original projective extract transform."""
    if len(heads)!=len(flags) or not carry:raise ValueError('shape or zero carry')
    values=[0]*len(heads)
    for i in range(len(heads)-1,-1,-1):
        n=carry;d=kmul(heads[i],n)
        if flags[i]:n,d=d,n
        for j in range(i-1,-1,-1):
            # Invert (n,d) -> ((d+h*n)/c,n)
            n,d=d,kmul(n,kappa(i)^kappa(j))^kmul(head_at(heads[j],j,i),d)
        if not d:raise ValueError('nonfinite original node')
        values[i]=kmul(n,kinv(d));carry=d
    if carry!=1:raise ValueError('original carry mismatch')
    return values

def local_encode(builder,head,excluded,flag,finite,helpers,reverse=False):
    """Actual gate IR for provided excluded word and finite indicator.

    Promises: if finite=1, finite input head differs from excluded unless
    flag=1 (head=0); if finite=0, flag=0 (excluded infinity).
    Helpers need len(head)-1 clean bits: equality flag and AND chain.
    Excluded and finite wires are preserved. No coherent computation of
    excluded from the prefix is hidden in this kernel.
    """
    if len(head)!=len(excluded) or len(helpers)<len(head)-1 or len(head)<2:raise ValueError('layout')
    if len(set(tuple(head)+tuple(excluded)+(flag,finite)+tuple(helpers)))!=2*len(head)+2+len(helpers):raise ValueError('overlap')
    eq=helpers[0];rest=helpers[1:]
    def xor_if_flag():
        for h,z in zip(head,excluded):yield 'CCX',(flag,z,h),()
    def toggle():
        for h,z in zip(head,excluded):yield 'CX',(z,h),()
        yield from measured_selector(head,eq,rest,builder)
        yield 'CCX',(finite,eq,flag),()
        yield from measured_selector(head,eq,rest,builder,True)
        for h,z in zip(head,excluded):yield 'CX',(z,h),()
    if reverse:
        yield from toggle();yield from xor_if_flag()
    else:
        yield from xor_if_flag();yield from toggle()
