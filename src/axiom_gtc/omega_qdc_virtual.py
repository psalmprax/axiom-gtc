"""Experimental algebraic virtualization of clean accumulators in KMB traces.
A virtual logical wire is an ANF in *current* physical wire values.  We
substitute inverse physical toggles into each live expression.  If a gate
cannot be lowered, materialize before it; no new KMB opcode is required.
The APEDP relation checker is separate and must admit the output.
"""
from collections import Counter

def var(q):return frozenset((1<<q,))
def mul(a,b,cap=512):
    if len(a)*len(b)>cap*16:raise ValueError('product budget')
    t=set()
    for x in a:
        for y in b:
            w=x|y
            if w in t:t.remove(w)
            else:t.add(w)
    if len(t)>cap:raise ValueError('term budget')
    return frozenset(t)

def substitute(p,q,delta,cap):
    # x_q -> x_q XOR delta, delta independent of x_q.
    m=1<<q;d=frozenset(v^m for v in p if v&m)
    out=p^mul(d,delta,cap)
    if len(out)>cap or any(v.bit_count()>2 for v in out):raise ValueError('virtual expression bound')
    return out

def monomial_wires(m):
    out=[]
    while m:
        x=m&-m;out.append(x.bit_length()-1);m^=x
    return tuple(out)

def toggle(q,p):
    out=[]
    for m in sorted(p):
        cs=monomial_wires(m)
        if q in cs or len(cs)>2:raise ValueError('non-reversible or high degree physical toggle')
        out.append(({0:17,1:33,2:49}[len(cs)],cs+(q,),None,None))
    return out

def phase(p):
    if 0 in p:raise ValueError('global negative phase not KMB expressible')
    out=[]
    for m in sorted(p):
        cs=monomial_wires(m)
        if len(cs)>3:raise ValueError('phase degree')
        out.append(({1:16,2:32,3:48}[len(cs)],cs,None,None))
    return out

def propose(events,starts,cap=128,force_close=None):
    """starts maps event index to clean wire; returns per-event lowerings,
    materializations, and virtual range evidence. Stop before guard scope.
    """
    active={};opened={};ranges=[];steps=[];depth=0;force_close=force_close or {}
    def flush(q,out,i):
        p=active.pop(q);out.extend(toggle(q,p));ranges.append((q,opened.pop(q),i))
    for i,(o,qs,b,c) in enumerate(events):
        pre=[];new=[];at=len(ranges)
        for q in force_close.get(i,()):
            if q in active:flush(q,pre,i)
        if i in starts and not depth:
            for q in starts[i]:
                if q not in active:
                    active={v:frozenset(m for m in p if not m>>q&1) for v,p in active.items()}
                    active[q]=frozenset();opened[q]=i;new.append(q)
        if not active:
            steps.append({'open':new,'close':[q for q,lo,hi in ranges[at:]],'pre':pre,'body':[(o,tuple(qs),b,c)]})
            if o==129:depth+=1
            if o==1:depth-=1
            continue
        # Handle measurement / guard operations by materializing dependencies.
        if o==129 or o==1 or o&128:
            for q in list(active):flush(q,pre,i)
        elif o==80:
            for q in list(active):
                if q==qs[0] or any(m>>qs[0]&1 for m in active[q]):flush(q,pre,i)
        elif o in (34,50):
            for q in list(active):
                if q in qs or any(any(m>>x&1 for x in qs) for m in active[q]):flush(q,pre,i)
        def attempt():
            a=dict(active);out=[]
            if not a:return a,[(o,tuple(qs),b,c)]
            def val(q):return a.get(q,var(q))
            def prod(x):
                p=frozenset({0})
                for q in x:p=mul(p,val(q),cap)
                return p
            if o in (17,33,49):
                q=qs[-1];delta=prod(qs[:-1])
                if q in a:
                    v=a[q]^delta
                    if len(v)>cap or any(m.bit_count()>2 for m in v):raise ValueError('virtual expression bound')
                    a[q]=v
                else:
                    if any(m>>q&1 for m in delta):raise ValueError('self-dependent toggle')
                    out=toggle(q,delta)
                    a={v:substitute(p,q,delta,cap) for v,p in a.items()}
            elif o in (16,32,48):
                out=phase(prod(qs))
            else:out=[(o,tuple(qs),b,c)]
            return a,out
        while True:
            try:a,g=attempt();break
            except ValueError:
                # A failure need not evict unrelated virtual accumulators.
                touched=[q for q in active if q in qs]
                dependent=[q for q,p in active.items() if any(any(m>>x&1 for x in qs) for m in p)]
                choices=touched or dependent or list(active)
                if not choices:raise
                q=max(choices,key=lambda q:(len(active[q]),q))
                flush(q,pre,i)
        active=a
        if o==129:depth+=1
        if o==1:depth-=1
        # Evidence rows store sparse start/finish and concrete emitted operations.
        ended=[q for q,lo,hi in ranges[at:]]
        steps.append({'open':new,'close':ended,'pre':pre,'body':g})
    tail=[]
    for q in list(active):flush(q,tail,len(events))
    return {'steps':steps,'tail':tail,'ranges':ranges}
