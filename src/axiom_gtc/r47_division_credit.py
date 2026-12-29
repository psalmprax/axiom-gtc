"""Matched repeated reciprocal evaluation pays forward phase debts in reverse.

Only for a paired compute/diagonal/uncompute schedule, with unchanged nonzero
scale operand and exact matched value path. Forward division is phase-debt
carrying. No quantum flags or classical masks are inferred from hidden data.
"""
from .r45_projective import (BASE3,tower,mul,lin,norm,inverse_measured,prod,swap,xor,deferred,phase_prod,phase_inverse,norm_phase,trace_product12,projected_phase,DELTA)
from .r46_projected_tensor import projected_product84

def pay(word,mask):
    if len(word)!=len(mask):raise ValueError('debt width')
    for q,b in zip(word,mask):yield 'PZ',(q,),(b,)

def deferred_credit(builder,d,a,b,tmp,credit):
    yield from prod(d,a,b,tmp);yield from swap(a,tmp)
    yield from pay(tmp,credit) # identical old value, before it is measured again
    mask,g=builder.hmr(tmp);yield from g
    return mask

def inverse_value(builder,d,x,scratch):
    if d==3:
        for o,q in BASE3:yield o,tuple(x[i] for i in q),()
        return None
    k=d//2;w,B,reverse=tower(d,k,True);delta=reverse[mul(w,w^1,d)]
    yield from lin([reverse[1<<i] for i in range(d)],x);u,v=x[:k],x[k:];N=tuple(scratch[:k]);rest=tuple(scratch[k:k+k])
    yield from norm(d,u,v,N,delta);credit=yield from inverse_value(builder,k,N,rest)
    m1=yield from deferred(builder,k,u,N,rest);m2=yield from deferred(builder,k,v,N,rest)
    # N is already the norm of the inverse. No extra inversion pair is needed without immediate phase settlement.
    yield from xor(v,u);yield from norm(d,u,v,N,delta);yield from lin(B,x)
    return credit,m1,m2

def inverse_exact_credit(builder,d,x,scratch,credit):
    if d==3:
        if credit is not None:raise ValueError('unexpected base credit')
        yield from inverse_measured(builder,d,x,scratch);return
    sub,cm1,cm2=credit;k=d//2;w,B,reverse=tower(d,k,True);delta=reverse[mul(w,w^1,d)]
    yield from lin([reverse[1<<i] for i in range(d)],x);u,v=x[:k],x[k:];N=tuple(scratch[:k]);rest=tuple(scratch[k:k+k])
    yield from norm(d,u,v,N,delta);yield from inverse_exact_credit(builder,k,N,rest,sub)
    m1=yield from deferred_credit(builder,k,u,N,rest,cm1);m2=yield from deferred_credit(builder,k,v,N,rest,cm2)
    yield from inverse_measured(builder,k,N,rest);yield from phase_prod(k,u,N,m1);yield from phase_prod(k,v,N,m2)
    yield from inverse_measured(builder,k,N,rest);yield from xor(v,u);yield from norm(d,u,v,N,delta);yield from lin(B,x)

def divide_value(builder,a,b,scratch):
    N=tuple(scratch[:12]);tmp=tuple(scratch[12:24]);u,v=b[:12],b[12:]
    yield from xor(v,u);m=yield from deferred(builder,24,a,b,scratch[:24]);yield from xor(v,u)
    yield from norm(24,u,v,N,DELTA);credit=yield from inverse_value(builder,12,N,tmp)
    m1=yield from deferred(builder,12,a[:12],N,tmp);m2=yield from deferred(builder,12,a[12:],N,tmp)
    maskN,g=builder.hmr(N);yield from g
    return m,tuple(m1)+tuple(m2),credit,maskN

def multiply_exact_credit(builder,a,b,scratch,credit):
    m0,mmid,invcredit,maskN=credit
    N=tuple(scratch[:12]);tmp=tuple(scratch[12:24]);helper=scratch[24];u,v=b[:12],b[12:]
    m=yield from deferred(builder,24,a,b,scratch[:24])
    yield from norm(24,u,v,N,DELTA);yield from inverse_exact_credit(builder,12,N,tmp,invcredit)
    yield from pay(N,maskN) # repeat of forward reciprocal norm
    yield from xor(v,u);yield from projected_product84(builder,a,b,tmp,m,helper)
    yield from trace_product12(tmp,N);mW,g=builder.hmr(tmp);yield from g;yield from projected_phase(a,b,m,mW)
    yield from xor(v,u);debt,g=builder.hmr(N);yield from g;yield from norm(24,u,v,N,DELTA);yield from phase_inverse(builder,12,N,debt,tmp)
    mn,g=builder.hmr(N);yield from g;yield from norm_phase(24,u,v,DELTA,mn)
    # Recreated original operand and its original conjugated-product intermediate.
    yield from pay(a,m0);yield from xor(v,u);yield from phase_prod(24,a,b,mmid);yield from xor(v,u)
