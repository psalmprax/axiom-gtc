"""Sparse nonlinear coordinate quotient for monomial reversible circuits.
One logical coordinate is represented as a Boolean ANF over the others.
Never measure/discard an unknown value, assume a guard, or bypass a phase.
A failed substitution is a hard rejection, not an unverified rewrite.
"""
from itertools import product

class Unsupported(ValueError):pass

def mul(a,b,cap=256):
    if len(a)*len(b)>4*cap:raise Unsupported("polynomial work cap")
    r=set()
    for x,y in product(a,b):
        m=x|y
        if m in r:r.remove(m)
        else:r.add(m)
    if len(r)>cap:raise Unsupported("polynomial term cap")
    return frozenset(r)

def substitute(p,t,delta,cap):
    bit=1<<t;out=set(p)
    for m in p:
        if m&bit:out.symmetric_difference_update(mul(frozenset((m^bit,)),delta,cap))
        if len(out)>cap:raise Unsupported("polynomial term cap")
    return frozenset(out)

def support(p):return set(i for m in p for i in ids(m))
def ids(x):
    while x:
        b=x&-x;yield b.bit_length()-1;x^=b

def emit_xor(poly,target,loc,guard):
    out=[]
    for m in sorted(poly):
        qs=tuple(loc[q] for q in ids(m))
        if target in qs or len(qs)>2:raise Unsupported("not a bounded reversible transvection")
        out.append((('X','CX','CCX')[len(qs)],qs+(target,),None,guard))
    return out

def emit_phase(poly,loc,guard):
    out=[]
    for m in sorted(poly):
        qs=tuple(loc[q] for q in ids(m))
        if len(qs)>3:raise Unsupported("phase degree")
        out.append((('NEG','Z','CZ','CCZ')[len(qs)],qs,None,guard))
    return out

def compile_virtual(n,omitted,initial,operations,*,cap=256,max_degree=3,require_affine_exit=False):
    if type(n)!=int or type(omitted)!=int or not 0<=omitted<n or not 1<=cap<=4096 or not 1<=max_degree<=6:raise ValueError("bounds")
    loc={q:i for i,q in enumerate(q for q in range(n) if q!=omitted)}
    p=frozenset(initial)
    def validate(p):
        if len(p)>cap or any(type(m)!=int or m<0 or m.bit_length()>n or m>>omitted&1 or m.bit_count()>max_degree for m in p):raise Unsupported("virtual relation out of bounds")
    validate(p);start=p;depth=0;out=[];trace=[]
    def expr(q):return p if q==omitted else frozenset((1<<q,))
    arity={"X":1,"CX":2,"CCX":3,"SWAP":2,"CSWAP":3,"NEG":0,"Z":1,"CZ":2,"CCZ":3,"HMR":1,"BIT_STORE0":0,"BIT_STORE1":0,"BIT_INVERT":0,"PUSH_CONDITION":0,"POP_CONDITION":0}
    for op,q,bit,guard in operations:
        q=tuple(q)
        if op not in arity:raise Unsupported("unsupported gate "+op)
        if len(q)!=arity[op]:raise ValueError("arity")
        if (bit is not None)!=(op in ("HMR","BIT_STORE0","BIT_STORE1","BIT_INVERT")) or any(type(v)!=int or v<0 for v in (bit,guard) if v is not None):raise ValueError("classical operands")
        if op=="POP_CONDITION" and guard is not None:raise ValueError("guarded pop")
        if any(type(x)!=int or not 0<=x<n for x in q) or len(set(q))!=len(q):raise ValueError("wire")
        active=bool(depth or guard is not None)
        before=p;chunk=[]
        if op in ('X','CX','CCX'):
            t=q[-1];delta=frozenset((0,))
            for c in q[:-1]:delta=mul(delta,expr(c),cap)
            if t==omitted:
                if active:raise Unsupported("guarded virtual update")
                p=p^delta
            else:
                if t in support(delta):raise Unsupported("singular target in substituted control")
                if omitted not in q:chunk=[(op,tuple(loc[x] for x in q),bit,guard)]
                else:chunk=emit_xor(delta,loc[t],loc,guard)
                pp=substitute(p,t,delta,cap)
                if active and pp!=p:raise Unsupported("guard-dependent virtual expression")
                p=pp
        elif op=='SWAP':
            a,b=q
            if omitted in q:raise Unsupported("virtual swap")
            def swap(m):
                return m^((1<<a)|(1<<b)) if bool(m>>a&1)!=bool(m>>b&1) else m
            pp=frozenset(swap(m) for m in p)
            if active and pp!=p:raise Unsupported("guard-dependent virtual swap")
            p=pp;chunk=[(op,tuple(loc[x] for x in q),bit,guard)]
        elif op=='CSWAP':
            if omitted in q or support(p)&set(q[1:]):raise Unsupported("controlled swap touches virtual relation")
            chunk=[(op,tuple(loc[x] for x in q),bit,guard)]
        elif op in ('NEG','Z','CZ','CCZ'):
            if omitted not in q:chunk=[(op,tuple(loc[x] for x in q),bit,guard)]
            else:
                poly=frozenset((0,))
                for c in q:poly=mul(poly,expr(c),cap)
                chunk=emit_phase(poly,loc,guard)
        elif op=='HMR':
            if omitted in q or support(p)&set(q):raise Unsupported("measurement loses virtual data")
            chunk=[(op,tuple(loc[x] for x in q),bit,guard)]
        elif op in ('BIT_STORE0','BIT_STORE1','BIT_INVERT','PUSH_CONDITION','POP_CONDITION'):
            if q:raise ValueError("classical quantum operands")
            if op=='PUSH_CONDITION':
                if guard is None:raise ValueError("missing guard")
                depth+=1
            if op=='POP_CONDITION':
                depth-=1
                if depth<0:raise ValueError("condition underflow")
            chunk=[(op,q,bit,guard)]
        else:raise Unsupported("unsupported gate "+op)
        validate(p);out+=chunk;trace.append((len(out),tuple(sorted(p)) if p!=before else None))
    if depth:raise Unsupported("unbalanced conditions")
    if require_affine_exit and any(m.bit_count()>1 for m in p):raise Unsupported("nonaffine exit")
    return {'width':n-1,'omitted':omitted,'initial':sorted(start),'final':sorted(p),'operations':out,'trace':trace,'physical_to_original':list(loc)}
