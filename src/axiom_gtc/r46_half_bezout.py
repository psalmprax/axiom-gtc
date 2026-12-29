"""Characteristic-two half-degree in-place Bézout chart (generic drops).

A monic odd-degree locator D=a²+x*b² is transformed into its normalized
Bézout pair p,q with p*a+q*b=1 plus retained final Euclid scaffold. Every
operation is emitted in the R45 measured gate IR. The inverse restores D,
not a complete normalized evaluator or decoder. The untouched evaluator
bank is included in addressed width.
"""
from dataclasses import dataclass
from functools import lru_cache
from .r44_dual_reciprocal import basis
from .r45_projective import F,Emitter,prod,lin,lx,constant,deferred,phase_prod,phase_inverse,inverse_measured,norm,norm_phase,xor,pmul,padd,pdiv,trim
from .r42_clean_inverse import clean_inverse
from .omega_tower_field import tower,mul
from .r41_series_gates import _word


def split_locator(D,projective=False):
    if len(D)<3 or len(D)%2!=0 or not D[-1] or (not projective and D[-1]!=1):raise ValueError('nonzero-leading odd-degree locator')
    return [F.power(c,2048) for c in D[::2]],[F.power(c,2048) for c in D[1::2]]


def bezout_reference(D,projective=False):
    a,b=split_locator(D,projective);A,B=a,b;p,q=[1],[];r,s=[],[1];degrees=[]
    while len(B)>1:
        if not B:raise ValueError('non-squarefree locator')
        Q,R=pdiv(A,B);degrees.append((len(A)-1,len(B)-1,len(R)-1))
        if len(R)!=len(B)-1:raise ValueError('nongeneric Euclid drop')
        A,B=B,R;p,r=r,trim(padd(p,pmul(Q,r)));q,s=s,trim(padd(q,pmul(Q,s)))
    if len(B)!=1 or not B[0]:raise ValueError('non-squarefree locator')
    c=F.inv(B[0]);return [F.mul(x,c) for x in r],[F.mul(x,c) for x in s],tuple(degrees)


@dataclass(frozen=True)
class Step:
    a:tuple; b:tuple; q0:int; q1:int|None
    @property
    def rem(self):return self.a[:len(self.b)-1]


@dataclass(frozen=True)
class Synth:
    p:tuple; q:tuple; q0:int; q1:int|None
    @property
    def out(self):return self.q,self.p+(self.q0,)+(() if self.q1 is None else (self.q1,))


@dataclass(frozen=True)
class Layout:
    m:int; euclid:tuple;synth:tuple;p:tuple;q:tuple;g:int;scaffold:tuple;shared_inverse:bool=True;interpolated:bool=False;compact:bool=False
    @property
    def width(self):return 12*(2*self.m+4-int(not self.shared_inverse))
    @property
    def first_aux(self):return 2*self.m
    @property
    def base_one(self):return self.first_aux+1
    @property
    def ci(self):return self.first_aux+2
    @property
    def temp(self):return self.first_aux+2+int(self.shared_inverse)


def layout(m,shared_inverse=True,interpolated=False,compact=False):
    if type(m) is not int or m<3 or m%2!=1:raise ValueError('odd degree >=3')
    A=tuple(range(0,m,2));B=tuple(range(1,m,2))+(2*m,);steps=[]
    while len(B)>1:
        diff=len(A)-len(B)
        if diff not in (0,1):raise ArithmeticError('layout degree')
        S=Step(A,B,A[-1] if diff==0 else A[-2],None if diff==0 else A[-1]);steps.append(S)
        A,B=B,S.rem
    g=B[0];p=();q=(2*m+1,);synth=[]
    for S in reversed(steps):
        T=Synth(p,q,S.q0,S.q1);synth.append(T);p,q=T.out
    allwords=tuple(p)+tuple(q)+tuple(A)+(g,)
    if len(set(allwords))!=len(allwords) or len(allwords)!=m+2:raise ArithmeticError('alias/coverage')
    return Layout(m,tuple(steps),tuple(synth),p,q,g,A,shared_inverse,interpolated,compact)


def _w(i):return _word(12,i)

def _mul(a,b,c):
    if len({a,b,c})!=3:raise ValueError('overlap')
    yield from prod(12,_w(a),_w(b),_w(c))


@lru_cache(None)
def _columns(c):return tuple(F.mul(c,1<<i) for i in range(12))


def _interpolated_update(q0,q1,source,target):
    n=len(target);src=tuple(source[:n]);out=tuple(target)
    if len(set((q0,q1)+src+out))!=2+2*n:raise ValueError('alias')
    # Each Lagrange evaluation product is applied through a reversible
    # source and target frame, conserving all dirty target contents.
    for x,row in enumerate(basis(12,n+1)):
        coeff=tuple(row[:n]);pivot=next((i for i,c in enumerate(coeff) if c),None)
        if pivot is None:continue
        p=out[pivot];scale=coeff[pivot]
        left=tuple(lx(_columns(x),_w(q1),_w(q0))) if x else ()
        right=tuple(g for j,w in enumerate(src[1:],1) if F.power(x,j) for g in lx(_columns(F.power(x,j)),_w(w),_w(src[0])))
        yield from left;yield from right
        if scale!=1:yield from constant(12,F.inv(scale),_w(p))
        fan=tuple(g for i,w in enumerate(out) if i!=pivot and coeff[i] for g in lx(_columns(coeff[i]),_w(p),_w(w)))
        yield from fan
        yield from _mul(q0,src[0],p)
        yield from reversed(fan)
        if scale!=1:yield from constant(12,scale,_w(p))
        yield from reversed(right);yield from reversed(left)


def _low_update(L,q0,q1,source,target):
    n=len(target)
    if q1 is not None and L.interpolated and n>=4:
        yield from _interpolated_update(q0,q1,source,target)
        return
    for i,t in enumerate(target):
        yield from _mul(q0,source[i],t)
        if q1 is not None and i:yield from _mul(q1,source[i-1],t)


def _load_inverse(b,L,owner):
    if not L.shared_inverse:return
    if L.compact:
        w,B,rev=tower(12,6,True);delta=rev[mul(w,w^1,12)]
        x=_w(owner);y=_w(L.ci);temp=_w(L.temp)
        yield from lin([rev[1<<i] for i in range(12)],x)
        u,v=x[:6],x[6:];N=temp[:6];scratch=temp[6:]
        yield from norm(12,u,v,N,delta)
        if getattr(b,"bezout_recursive_credit",False):
            from .r48_phase_credit import inverse_exact
            yield from inverse_exact(b,6,N,scratch)
        else:yield from inverse_measured(b,6,N,scratch)
        yield from xor(v,u);yield from prod(6,u,N,y[:6]);yield from xor(v,u)
        yield from prod(6,v,N,y[6:])
        # N now equals norm(y) in the same tower coordinates. Erase by
        # measuring and paying its quadratic phase directly on y.
        mask,g=b.hmr(N);yield from g;yield from norm_phase(12,y[:6],y[6:],delta,mask)
        yield from lin(B,x);yield from lin(B,y)
    else:
        for op,q in clean_inverse(12,_w(owner),_w(L.ci),_w(L.temp)):yield op,q,()
    if getattr(b,'bezout_defer',False) and getattr(b,'bezout_reverse',False):
        if not b.bezout_debts:raise ValueError('missing reciprocal phase debt')
        old,mask=b.bezout_debts.pop()
        if old!=owner:raise ValueError('reciprocal debt owner mismatch')
        for w,m in zip(_w(L.ci),mask):yield 'PZ',(w,),(m,)


def _clear_inverse(b,L,owner):
    if not L.shared_inverse:return
    mask,g=b.hmr(_w(L.ci));yield from g
    if getattr(b,'bezout_defer',False) and not getattr(b,'bezout_reverse',False):
        b.bezout_debts.append((owner,mask));return
    if getattr(b,"bezout_recursive_credit",False):
        from .r48_phase_credit import phase_inverse_credited
        yield from phase_inverse_credited(b,12,_w(owner),mask,_w(L.temp))
    else:yield from phase_inverse(b,12,_w(owner),mask,_w(L.temp))


def _scale(b,L,w,owner,divide):
    if not L.shared_inverse:
        if divide:yield from inverse_measured(b,12,_w(owner),_w(L.temp))
        mask=yield from deferred(b,12,_w(w),_w(owner),_w(L.temp))
        yield from inverse_measured(b,12,_w(owner),_w(L.temp))
        yield from phase_prod(12,_w(w),_w(owner),mask)
        if not divide:yield from inverse_measured(b,12,_w(owner),_w(L.temp))
        return
    a,r=(L.ci,owner) if divide else (owner,L.ci)
    m=yield from deferred(b,12,_w(w),_w(a),_w(L.temp))
    yield from phase_prod(12,_w(w),_w(r),m)


def _euclid(b,L,S,reverse):
    lead=S.b[-1]
    if not reverse:
        yield from _load_inverse(b,L,lead)
        if S.q1 is not None:
            yield from _scale(b,L,S.q1,lead,True)
            if len(S.b)>1:yield from _mul(S.q1,S.b[-2],S.q0)
        yield from _scale(b,L,S.q0,lead,True)
        yield from _clear_inverse(b,L,lead)
    yield from _low_update(L,S.q0,S.q1,S.b,S.rem)
    if reverse:
        yield from _load_inverse(b,L,lead)
        yield from _scale(b,L,S.q0,lead,False)
        if S.q1 is not None:
            if len(S.b)>1:yield from _mul(S.q1,S.b[-2],S.q0)
            yield from _scale(b,L,S.q1,lead,False)
        yield from _clear_inverse(b,L,lead)


def _synthesize(b,L,S,reverse):
    lead=S.q[-1]
    # p has length degree(q), so existing p receives the low coefficients;
    # the released quotient words become the new high coefficients.
    if len(S.p)!=len(S.q)-1:raise ArithmeticError('generic Bezout degrees')
    if reverse:
        yield from _load_inverse(b,L,lead)
        if S.q1 is not None:
            yield from _scale(b,L,S.q1,lead,True)
            if len(S.q)>1:yield from _mul(S.q1,S.q[-2],S.q0)
        yield from _scale(b,L,S.q0,lead,True)
        yield from _clear_inverse(b,L,lead)
    yield from _low_update(L,S.q0,S.q1,S.q,S.p)
    if not reverse:
        yield from _load_inverse(b,L,lead)
        yield from _scale(b,L,S.q0,lead,False)
        if S.q1 is not None:
            if len(S.q)>1:yield from _mul(S.q1,S.q[-2],S.q0)
            yield from _scale(b,L,S.q1,lead,False)
        yield from _clear_inverse(b,L,lead)


def _normalize(b,L,reverse):
    yield from _load_inverse(b,L,L.g)
    for w in L.p+L.q:yield from _scale(b,L,w,L.g,not reverse)
    yield from _clear_inverse(b,L,L.g)


def gates(m,builder,reverse=False,normalize=True,shared_inverse=True,interpolated=False,compact=False,defer_cleanup=False,recursive_credit=False,projective=False,borrowed_base=False):
    if defer_cleanup and not shared_inverse:raise ValueError('deferred phase requires shared inverse')
    if recursive_credit and not (shared_inverse and compact):raise ValueError("recursive credit requires compact shared inverse")
    builder.bezout_recursive_credit=recursive_credit
    builder.bezout_defer=defer_cleanup;builder.bezout_reverse=reverse
    if defer_cleanup:
        if not reverse:
            if getattr(builder,'bezout_debts',[]):raise ValueError('unsettled prior phase debt')
            builder.bezout_debts=[]
        elif not getattr(builder,'bezout_debts',[]):raise ValueError('missing forward phase ledger')
    L=layout(m,shared_inverse,interpolated,compact);sq=[F.square(1<<j) for j in range(12)];rt=[F.power(1<<j,2048) for j in range(12)]
    if not reverse:
        for w in range(m):yield from lin(rt,_w(w))
        if projective:yield from lin(rt,_w(L.first_aux))
        else:yield 'X',(_w(L.first_aux)[0],),()
        for S in L.euclid:yield from _euclid(builder,L,S,False)
        if not borrowed_base:yield 'X',(_w(L.base_one)[0],),()
        for S in L.synth:yield from _synthesize(builder,L,S,False)
        if normalize:yield from _normalize(builder,L,False)
    else:
        if normalize:yield from _normalize(builder,L,True)
        for S in reversed(L.synth):yield from _synthesize(builder,L,S,True)
        if not borrowed_base:yield 'X',(_w(L.base_one)[0],),()
        for S in reversed(L.euclid):yield from _euclid(builder,L,S,True)
        if projective:yield from lin(sq,_w(L.first_aux))
        else:yield 'X',(_w(L.first_aux)[0],),()
        for w in range(m):yield from lin(sq,_w(w))
        if defer_cleanup and builder.bezout_debts:raise ValueError('unsettled reciprocal phase debt')


def read_words(v,ids):return [(v>>(12*i))&4095 for i in ids]
