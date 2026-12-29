"""In-place characteristic-two shared RHS normalizer, generic Euclid path.

Input D full (m+1) words, N m words; output D unchanged and R=N/D' mod D.
Uses two 12-bit scratch words, no separate polynomial copy. All operations
are explicit R45/R48 signed measured gates. Nongeneric degree drops outside
this fixed circuit's promise; no dynamic control or official score claim.
"""
from dataclasses import dataclass
from .r45_projective import F,lin,lx,constant,swap,Emitter,pdiv,trim
from .r46_half_bezout import _w,_mul,_load_inverse,_clear_inverse,_scale,_low_update,_columns
from .r44_dual_reciprocal import rect,basis

@dataclass(frozen=True)
class Workspace:
    m:int
    shared_inverse:bool=True
    compact:bool=True
    interpolated:bool=True
    @property
    def ci(self):return 2*self.m+1
    @property
    def temp(self):return 2*self.m+2
    @property
    def width(self):return 12*(2*self.m+3)


def _divide_equal(b,L,A,B,reverse=False):
    """A and B have same allocated length; retain scalar quotient at A[-1]."""
    lead=B[-1];q=A[-1]
    yield from _load_inverse(b,L,lead)
    if not reverse:yield from _scale(b,L,q,lead,True)
    for i,t in enumerate(A[:-1]):yield from _mul(q,B[i],t)
    if reverse:yield from _scale(b,L,q,lead,False)
    yield from _clear_inverse(b,L,lead)


def _divide_step_loaded(b,L,B,A,reverse=False):
    """Divide B by A (degree difference one), assuming inverse(A[-1]) live."""
    q0,q1=B[-2:];lead=A[-1]
    if not reverse:
        yield from _scale(b,L,q1,lead,True)
        yield from _mul(q1,A[-2],q0)
        yield from _scale(b,L,q0,lead,True)
    yield from _low_update(L,q0,q1,A,B[:-2])
    if reverse:
        yield from _scale(b,L,q0,lead,False)
        yield from _mul(q1,A[-2],q0)
        yield from _scale(b,L,q1,lead,False)


def _rhs_div_loaded(b,L,N,A,reverse=False):
    """One scalar quotient in final word of each RHS."""
    lead=A[-1]
    for V in N:
        if not reverse:yield from _scale(b,L,V[-1],lead,True)
        for i,t in enumerate(V[:-1]):yield from _mul(V[-1],A[i],t)
        if reverse:yield from _scale(b,L,V[-1],lead,False)


def _cross_eval(A,B,T,aa,ab,ba,bb,lo,hi):
    n=ab-aa+bb-ba-1;offset=aa+ba;ar=tuple(A[i] for i in range(aa,ab));br=tuple(B[j] for j in range(ba,bb));ids=tuple(range(max(lo,offset),min(hi,offset+n)))
    # Coefficient arrays may contain padding None (only especially coupled
    # parity coefficients use it). Choose first occupied pivot per side.
    def source_frame(words,x):
        active=[(i,w) for i,w in enumerate(words) if w is not None and F.power(x,i)]
        if not active:return None,(),()
        pi,p=active[0];scale=F.power(x,pi)
        first=tuple(constant(12,scale,_w(p))) if scale!=1 else ()
        shear=tuple(g for i,w in active[1:] for g in lx(_columns(F.power(x,i)),_w(w),_w(p)))
        return p,first+shear,tuple(reversed(shear))+(tuple(constant(12,F.inv(scale),_w(p))) if scale!=1 else ())
    for x,row in enumerate(basis(12,n)):
        C=tuple(row[k-offset] for k in ids);j=next((i for i,c in enumerate(C) if c),None)
        if j is None:continue
        a,af,arv=source_frame(ar,x);b,bf,brv=source_frame(br,x)
        if a is None or b is None:continue
        dest=tuple(T[k] for k in ids);p=dest[j];scale=C[j]
        if len(set((a,b,p)))!=3:raise ValueError('cross alias')
        yield from af;yield from bf
        if scale!=1:yield from constant(12,F.inv(scale),_w(p))
        fan=tuple(g for i,w in enumerate(dest) if i!=j and C[i] for g in lx(_columns(C[i]),_w(p),_w(w)))
        yield from fan;yield from _mul(a,b,p);yield from reversed(fan)
        if scale!=1:yield from constant(12,scale,_w(p))
        yield from brv;yield from arv


def _cross(L,A,B,T,lo,mid,hi):
    _,plan=rect(1,lo,mid,1,len(B),mid,hi,4096,L.interpolated)
    for kind,step,aa,ab,ba,bb,l,h in plan:
        if kind=='D':
            for i in range(aa,ab):
                for j in range(ba,bb):
                    if l<=i+j<h and A[i] is not None and B[j] is not None:yield from _mul(A[i],B[j],T[i+j])
        else:yield from _cross_eval(A,B,T,aa,ab,ba,bb,l,h)


def _ratio_loaded(b,L,C,A,reverse=False):
    """In-place triangular series division using disjoint cross products."""
    lead=A[-1];p=tuple(reversed(A))
    def visit(lo,hi):
        if hi-lo==1:
            yield from _scale(b,L,C[lo],lead,not reverse);return
        mid=(lo+hi)//2
        if reverse:
            yield from visit(mid,hi);yield from _cross(L,C,p,C,lo,mid,hi);yield from visit(lo,mid)
        else:
            yield from visit(lo,mid);yield from _cross(L,C,p,C,lo,mid,hi);yield from visit(mid,hi)
    yield from visit(0,len(C))


def _rotate(V,reverse):
    for i in (range(len(V)-1) if reverse else range(len(V)-2,-1,-1)):
        yield from swap(_w(V[i]),_w(V[i+1]))


def _solve_synth(b,L,N,q0,q1,C,reverse=False):
    """Q=S+floor(B R/A), represented as a lower-triangular convolution."""
    P=(None,q0)+tuple(C)
    for V in N:
        R,S=V[:-1],V[-1];W=tuple(reversed(R))+(S,)
        if reverse:yield from _rotate(V,True)
        def visit(lo,hi):
            if hi-lo==1:
                if W[lo]!=S:yield from _scale(b,L,W[lo],q1,reverse)
                return
            mid=(lo+hi)//2
            if reverse:
                yield from visit(lo,mid);yield from _cross(L,W,P,W,lo,mid,hi);yield from visit(mid,hi)
            else:
                yield from visit(mid,hi);yield from _cross(L,W,P,W,lo,mid,hi);yield from visit(lo,mid)
        yield from visit(0,len(W))
        if not reverse:yield from _rotate(V,False)


def _solve(b,L,B,A,N,reverse=False):
    """In-place N->A^-1 N mod B for each n-word RHS; restore both polys."""
    n=len(B)-1;lead=A[-1]
    if len(A)!=n or any(len(V)!=n for V in N):raise ValueError('generic solve dimensions')
    if n==1:
        yield from _load_inverse(b,L,lead)
        for V in N:yield from _scale(b,L,V[0],lead,not reverse)
        yield from _clear_inverse(b,L,lead);return
    C=tuple(reversed(B[:-2]));q0,q1=B[-2:]
    yield from _load_inverse(b,L,lead)
    yield from _divide_step_loaded(b,L,B,A,False)
    if not reverse:yield from _rhs_div_loaded(b,L,N,A,False)
    yield from _clear_inverse(b,L,lead)
    if not reverse:yield from _solve(b,L,A,B[:-2],tuple(V[:-1] for V in N),False)
    yield from _load_inverse(b,L,lead);yield from _ratio_loaded(b,L,C,A,False);yield from _clear_inverse(b,L,lead)
    yield from _load_inverse(b,L,q1);yield from _solve_synth(b,L,N,q0,q1,C,reverse);yield from _clear_inverse(b,L,q1)
    yield from _load_inverse(b,L,lead);yield from _ratio_loaded(b,L,C,A,True);yield from _clear_inverse(b,L,lead)
    if reverse:yield from _solve(b,L,A,B[:-2],tuple(V[:-1] for V in N),True)
    yield from _load_inverse(b,L,lead)
    if reverse:yield from _rhs_div_loaded(b,L,N,A,True)
    yield from _divide_step_loaded(b,L,B,A,True);yield from _clear_inverse(b,L,lead)


def _solve_series(b,L,B,A,N,reverse=False):
    """N->V_n=rev(A^-1 N mod B)/rev(B) mod t^n, retaining D."""
    n=len(B)-1;lead=A[-1]
    if len(A)!=n or any(len(V)!=n for V in N):raise ValueError('generic solve dimensions')
    if n==1:
        owners=(lead,B[-1])
        for owner in (owners[::-1] if reverse else owners):
            yield from _load_inverse(b,L,owner)
            for V in N:yield from _scale(b,L,V[0],owner,not reverse)
            yield from _clear_inverse(b,L,owner)
        return
    q1=B[-1]
    yield from _load_inverse(b,L,lead)
    yield from _divide_step_loaded(b,L,B,A,False)
    if not reverse:
        yield from _rhs_div_loaded(b,L,N,A,False)
    else:
        # Undo final V coefficient first, before recursing lower series.
        for V in N:
            yield from _scale(b,L,V[-1],lead,False)
            for j in range(1,n):yield from _mul(A[n-1-j],V[n-1-j],V[-1])
    yield from _clear_inverse(b,L,lead)
    if not reverse:yield from _solve_series(b,L,A,B[:-2],tuple(V[:-1] for V in N),False)
    yield from _load_inverse(b,L,q1)
    for V in N:yield from _scale(b,L,V[-1],q1,not reverse)
    yield from _clear_inverse(b,L,q1)
    if reverse:yield from _solve_series(b,L,A,B[:-2],tuple(V[:-1] for V in N),True)
    yield from _load_inverse(b,L,lead)
    if reverse:yield from _rhs_div_loaded(b,L,N,A,True)
    else:
        for V in N:
            for j in range(1,n):yield from _mul(A[n-1-j],V[n-1-j],V[-1])
            yield from _scale(b,L,V[-1],lead,True)
    yield from _divide_step_loaded(b,L,B,A,True);yield from _clear_inverse(b,L,lead)


def _reverse_words(V):
    for i in range(len(V)//2):yield from swap(_w(V[i]),_w(V[-1-i]))


def _series_to_quotient(b,L,B,N,reverse=False):
    """V<->rev(Q)/rev(B): one top-level triangular series conversion."""
    lead=B[-1];yield from _load_inverse(b,L,lead)
    for V in N:
        if reverse:yield from _reverse_words(V)
        yield from _ratio_loaded(b,L,V,B,not reverse)
        if not reverse:yield from _reverse_words(V)
    yield from _clear_inverse(b,L,lead)


def _permute_words(src,dst,reverse=False):
    """Move logical output word order src to destination positions dst."""
    pos=list(src);moves=[]
    for i,w in enumerate(dst):
        j=pos.index(w)
        if j!=i:moves.append((src[i],src[j]));pos[i],pos[j]=pos[j],pos[i]
    # Here moves swap contents among src positions to arrange dst IDs.
    # For desired values from src[j] to physical dst[j], inverse of this.
    for a,b in (moves if reverse else reversed(moves)):yield from swap(_w(a),_w(b))


def _couple(L,A,B,t0,t1,k,reverse=False):
    n=len(t0);C=tuple(reversed(A));N=tuple(range(L.m+1,2*L.m+1))
    out=(k,)+tuple(w for i in range(n) for w in (t0[i],t1[i]))
    W=tuple(w for i in range(n-1,-1,-1) for w in (t1[i],t0[i]))+(k,)
    P=tuple(v for c in C[:n] for v in (None,c))
    if reverse:yield from _permute_words(out,N,True)
    def visit(lo,hi):
        if hi-lo<=1:return
        mid=(lo+hi)//2
        if reverse:
            yield from visit(lo,mid);yield from _cross(L,W,P,W,lo,mid,hi);yield from visit(mid,hi)
        else:
            yield from visit(mid,hi);yield from _cross(L,W,P,W,lo,mid,hi);yield from visit(lo,mid)
    yield from visit(0,len(W))
    if not reverse:yield from _permute_words(out,N)


def _series_couple(b,L,A,B,v0,v1,k,reverse=False):
    """Directly form reversed R from solution series, no top quotient/ratio.

    r0^rev = B^rev*v1 + t*A^rev*v0 + k*t^n (truncate each product)
    r1^rev = A^rev*v1 + B^rev*v0 (mod t^n).
    """
    n=len(v0);P=tuple(reversed(A));Q=tuple(reversed(B));lead=B[-1]
    N=tuple(range(L.m+1,2*L.m+1));out=(k,)+tuple(w for i in range(n-1,-1,-1) for w in (v0[i],v1[i]))
    def last():
        for j in range(n):yield from _mul(P[n-1-j],v0[j],k)
    if reverse:yield from _permute_words(out,N,True)
    else:yield from last()
    yield from _load_inverse(b,L,lead)
    Pshift=(None,)+P
    def cross(lo,mid,hi):
        # All lower source blocks are untouched until the cross update.
        yield from _cross(L,v1,Q,v1,lo,mid,hi)
        yield from _cross(L,v0,Pshift,v1,lo,mid,hi)
        yield from _cross(L,v0,Q,v0,lo,mid,hi)
        yield from _cross(L,v1,P,v0,lo,mid,hi)
    def visit(lo,hi):
        if hi-lo==1:
            if reverse:
                yield from _scale(b,L,v1[lo],lead,True)
                yield from _mul(P[0],v1[lo],v0[lo])
                yield from _scale(b,L,v0[lo],lead,True)
            else:
                yield from _scale(b,L,v0[lo],lead,False)
                yield from _mul(P[0],v1[lo],v0[lo])
                yield from _scale(b,L,v1[lo],lead,False)
            return
        mid=(lo+hi)//2
        if reverse:
            yield from visit(lo,mid);yield from cross(lo,mid,hi);yield from visit(mid,hi)
        else:
            yield from visit(mid,hi);yield from cross(lo,mid,hi);yield from visit(lo,mid)
    yield from visit(0,n);yield from _clear_inverse(b,L,lead)
    if reverse:yield from last()
    else:yield from _permute_words(out,N)


def gates(m,builder,reverse=False,interpolated=True,series=False,direct_series=False,defer_cleanup=False):
    if type(m) is not int or m<3 or m%2!=1:raise ValueError('odd degree')
    if direct_series and not series:raise ValueError('direct series requires series solver')
    L=Workspace(m,interpolated=interpolated)
    builder.bezout_recursive_credit=True;builder.bezout_defer=defer_cleanup;builder.bezout_reverse=reverse
    if defer_cleanup:
        if reverse:
            if not getattr(builder,'bezout_debts',[]):raise ValueError('missing forward inverse ledger')
        else:
            if getattr(builder,'bezout_debts',[]):raise ValueError('prior inverse ledger remains')
            builder.bezout_debts=[]
    A=tuple(range(0,m+1,2));B=tuple(range(1,m+1,2));N=tuple(range(m+1,2*m+1));n0=N[::2];n1=N[1::2];t0=n0[:-1];t1=n1;k=n0[-1]
    rt=tuple(F.power(1<<j,2048) for j in range(12));sq=tuple(F.square(1<<j) for j in range(12))
    for w in range(2*m+1):yield from lin(rt,_w(w))
    if not reverse:
        yield from _divide_equal(builder,L,n0,B)
        yield from _divide_equal(builder,L,A,B)
        if series:
            yield from _solve_series(builder,L,B,A[:-1],(t0,t1))
            if not direct_series:yield from _series_to_quotient(builder,L,B,(t0,t1))
        else:yield from _solve(builder,L,B,A[:-1],(t0,t1))
        yield from _divide_equal(builder,L,A,B,True)
    if direct_series:yield from _series_couple(builder,L,A,B,t0,t1,k,reverse)
    else:
        lead=B[-1];C=tuple(reversed(A))
        yield from _load_inverse(builder,L,lead);yield from _ratio_loaded(builder,L,C,B)
        yield from _couple(L,A,B,t0,t1,k,reverse)
        yield from _ratio_loaded(builder,L,C,B,True);yield from _clear_inverse(builder,L,lead)
    if reverse:
        yield from _divide_equal(builder,L,A,B)
        if series:
            if not direct_series:yield from _series_to_quotient(builder,L,B,(t0,t1),True)
            yield from _solve_series(builder,L,B,A[:-1],(t0,t1),True)
        else:yield from _solve(builder,L,B,A[:-1],(t0,t1),True)
        yield from _divide_equal(builder,L,A,B,True)
        yield from _divide_equal(builder,L,n0,B,True)
    for w in range(2*m+1):yield from lin(sq,_w(w))
    if defer_cleanup and reverse and builder.bezout_debts:raise ValueError('unsettled inverse ledger')


def generic_profile(D):
    if len(D)<4 or len(D)%2 or not D[-1]:raise ValueError('odd nonzero leading locator')
    A=[F.power(c,2048) for c in D[::2]];B=[F.power(c,2048) for c in D[1::2]]
    _,A=pdiv(A,B)
    n=len(B)-1
    if len(A)!=n:raise ValueError('exceptional first remainder degree')
    while n>1:
        _,R=pdiv(B,A)
        if len(R)!=n-1:raise ValueError('exceptional Euclid drop')
        B,A=A,R;n-=1
    return True


def synthesis_wire_map(m):
    """Map standalone D,N,scratch order onto R48 synthesis's physical bank."""
    from .r46_synthesis import layout,flat,bank
    N,D,_=layout(m);scratch=bank(24*m+24,25)
    wire=flat(D)+flat(N)+scratch[:24]
    if len(wire)!=Workspace(m).width or len(set(wire))!=len(wire):raise ValueError('incompatible synthesis layout')
    return wire


def mapped_gates(m,builder,reverse=False,interpolated=True,series=False,direct_series=False,defer_cleanup=False):
    wire=synthesis_wire_map(m)
    for op,q,c in gates(m,builder,reverse,interpolated,series,direct_series,defer_cleanup):yield op,tuple(wire[i] for i in q),c
