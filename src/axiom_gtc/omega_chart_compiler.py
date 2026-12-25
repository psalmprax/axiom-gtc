"""Dynamic sparse Boolean chart compression of monomial reversible circuits.

The chart is a graph: omitted logical values are ANFs of materialized
coordinates. A unit Boolean derivative allows an in-place exchange,
without allocating another qubit. Every pivot and gate has its own trace.
All costs include emitted pivot gates; full-width boundary decode is
reported separately. No assumption of free nonlinear reconstruction.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from .omega_virtual_coordinate import Unsupported,mul,substitute,support,ids,emit_xor,emit_phase

ARITY={'X':1,'CX':2,'CCX':3,'SWAP':2,'CSWAP':3,'NEG':0,'Z':1,'CZ':2,'CCZ':3,
       'HMR':1,'BIT_STORE0':0,'BIT_STORE1':0,'BIT_INVERT':0,'PUSH_CONDITION':0,'POP_CONDITION':0}
COSTED={'CCX','CCZ','CSWAP'}
CLASSICAL={'BIT_STORE0','BIT_STORE1','BIT_INVERT','PUSH_CONDITION','POP_CONDITION'}

def gate(g,n):
    o,q,b,h=g;q=tuple(q)
    if o not in ARITY or len(q)!=ARITY[o] or len(set(q))!=len(q) or any(type(v)!=int or not 0<=v<n for v in q):raise ValueError('gate')
    if (b is not None)!=(o in {'HMR','BIT_STORE0','BIT_STORE1','BIT_INVERT'}) or any(type(v)!=int or v<0 for v in (b,h) if v is not None):raise ValueError('classical operand')
    if (o=='PUSH_CONDITION' and h is None) or (o=='POP_CONDITION' and h is not None):raise ValueError('condition')
    return o,q,b,h

def cost(ops):
    return sum(o in COSTED for o,*_ in ops)

@dataclass
class Chart:
    slots:tuple # physical index -> logical label
    relations:dict # omitted label -> frozenset of monomial masks
    loc:dict

    @classmethod
    def make(cls,slots,relations):
        slots=tuple(slots)
        return cls(slots,dict(relations),{q:i for i,q in enumerate(slots)})

    def expr(self,q):
        return self.relations.get(q,frozenset((1<<q,)))

    def serialize(self):
        return {'slots':list(self.slots),'relations':[[q,sorted(p)] for q,p in sorted(self.relations.items())]}

def validate(c,n,cap,degree):
    if len(c.loc)!=len(c.slots) or set(c.loc)&set(c.relations) or set(c.loc)|set(c.relations)!=set(range(n)):raise ValueError('partition')
    omit=sum(1<<q for q in c.relations)
    for p in c.relations.values():
        if len(p)>cap or any(type(m)!=int or m<0 or m.bit_length()>n or m&omit or m.bit_count()>degree for m in p):raise Unsupported('chart polynomial cap/partition')

def replace_var(p,q,new,cap):
    # p[q <- new] = p[q <- q xor (q xor new)]
    return substitute(p,q,new^frozenset((1<<q,)),cap)

def pivot(c,u,x,cap,degree,n):
    """Exchange materialized x and virtual u if u = x xor r, x absent in r."""
    p=c.relations[u];xmask=1<<x
    if x not in c.loc or xmask not in p or any(m!=xmask and m&xmask for m in p):raise Unsupported('nonunit pivot')
    rest=p^frozenset((xmask,))
    # Physical slot x becomes u. XOR r using other slots, no scratch.
    emit=emit_xor(rest,c.loc[x],c.loc,None)
    xexpr=rest^frozenset((1<<u,))
    rel={v:replace_var(f,x,xexpr,cap) for v,f in c.relations.items() if v!=u}
    rel[x]=xexpr
    slots=list(c.slots);slots[c.loc[x]]=u
    out=Chart.make(slots,rel);validate(out,n,cap,degree)
    return out,emit

def transpose_mask(m,a,b):
    if bool(m>>a&1)!=bool(m>>b&1):m^=(1<<a)|(1<<b)
    return m

def direct(c,g,depth,cap,degree,n,random_bit=None):
    o,q,b,h=g;active=bool(depth or h is not None)
    rel=c.relations;loc=c.loc;slots=c.slots;new=rel;chunk=[]
    if o in ('X','CX','CCX'):
        t=q[-1];delta=frozenset((0,))
        for a in q[:-1]:delta=mul(delta,c.expr(a),cap)
        if t in rel:
            if active:raise Unsupported('conditional virtual update')
            new=dict(rel);new[t]=rel[t]^delta
        else:
            if t in support(delta):raise Unsupported('singular update')
            if not any(a in rel for a in q):chunk=[(o,tuple(loc[a] for a in q),b,h)]
            else:chunk=emit_xor(delta,loc[t],loc,h)
            mask=1<<t
            new={v:substitute(p,t,delta,cap) if any(m&mask for m in p) else p for v,p in rel.items()}
    elif o=='SWAP' and not active:
        a,z=q
        def f(v):return z if v==a else a if v==z else v
        new={f(v):frozenset(transpose_mask(m,a,z) for m in p) for v,p in rel.items()}
        slots=tuple(map(f,slots))
    elif o in ('SWAP','CSWAP'):
        if any(a in rel for a in q):raise Unsupported('controlled swap on omitted wire')
        # For a guarded physical swap, only unchanged virtual equations are safe.
        a,z=q[-2:]
        if o=='SWAP':new={v:frozenset(transpose_mask(m,a,z) for m in p) for v,p in rel.items()}
        else:
            d=mul(c.expr(q[0]),c.expr(a)^c.expr(z),cap)
            # Exact simultaneous substitution in the self-inverse swap.
            def simultaneous(p):
                result=frozenset()
                for m in p:
                    if not (m & ((1<<a)|(1<<z))):result^=frozenset((m,));continue
                    term=frozenset((m&~((1<<a)|(1<<z)),))
                    if m>>a&1:term=mul(term,c.expr(a)^d,cap)
                    if m>>z&1:term=mul(term,c.expr(z)^d,cap)
                    result^=term
                return result
            new={v:simultaneous(p) for v,p in rel.items()}
        chunk=[(o,tuple(loc[a] for a in q),b,h)]
    elif o in ('NEG','Z','CZ','CCZ'):
        if not any(a in rel for a in q):chunk=[(o,tuple(loc[a] for a in q),b,h)]
        else:
            p=frozenset((0,))
            for a in q:p=mul(p,c.expr(a),cap)
            chunk=emit_phase(p,loc,h)
    elif o=='HMR':
        u=q[0]
        if u in rel:
            if active or random_bit is None:raise Unsupported('virtual measurement needs independent outcome')
            # Reservoir must have been generated on known zero scratch at a
            # certified outer boundary. Copy the independent outcome, then
            # apply HMR's exact conditional signed phase and set u=0.
            chunk=[('BIT_STORE0',(),b,None),('BIT_INVERT',(),b,random_bit)]+emit_phase(rel[u],loc,b)
            new=dict(rel);new[u]=frozenset()
        else:
            if any(u in support(p) for p in rel.values()):raise Unsupported('measurement dependency')
            chunk=[(o,(loc[u],),b,h)]
    elif o in CLASSICAL:
        chunk=[g]
    else:raise Unsupported('unsupported')
    if active and (new!=rel or slots!=c.slots):raise Unsupported('conditional chart change')
    out=Chart.make(slots,new) if slots!=c.slots else Chart(c.slots,new,c.loc)
    if new!=rel or slots!=c.slots:validate(out,n,cap,degree)
    return out,chunk

def chart_decode_cost(c):
    # Explicit reconstruction into fresh zero wires: each quadratic monomial
    # requires one CCX. Higher degree is not declared implementable here.
    if any(m.bit_count()>2 for p in c.relations.values() for m in p):return None
    return sum(m.bit_count()==2 for p in c.relations.values() for m in p)

def chart_decode(c):
    """Full logical-width explicit decoder, with omitted wires initially zero.
    The input logical wires are arranged according to c.slots, not compact
    indices. Returns literal source-label gates, no virtual free reconstruction.
    """
    loc={q:q for q in c.loc}
    return [g for u,p in sorted(c.relations.items()) for g in emit_xor(p,u,loc,None)]

@lru_cache(maxsize=16384)
def polar_cost(p):
    # Independent decoder later constructs the actual product terms; this
    # estimate is only a search heuristic (quadratic polar rank / 2).
    if any(m.bit_count()>2 for m in p):return 100000
    rows={}
    for m in p:
        if m.bit_count()==2:
            a,b=tuple(ids(m));rows[a]=rows.get(a,0)^(1<<b);rows[b]=rows.get(b,0)^(1<<a)
    basis={}
    for v in rows.values():
        while v:
            h=v.bit_length()-1
            if h not in basis:basis[h]=v;break
            v^=basis[h]
    return len(basis)//2

def score(c,ops):
    d=min(sum(polar_cost(p) for p in c.relations.values()),len({m for p in c.relations.values() for m in p if m.bit_count()==2})) if all(m.bit_count()<=2 for p in c.relations.values() for m in p) else 100000
    return (cost(ops)+d,cost(ops),len(ops),sum(map(len,c.relations.values())))

def pivot_options(c,g,limit):
    # Include unrelated pivots only after pivots addressing current operands.
    o,q,_,_=g;qs=set(q);t=q[-1] if q else -1
    options=[]
    for u,p in c.relations.items():
        nonlinear_support=0
        for m in p:
            if m.bit_count()>1:nonlinear_support|=m
        for m in p:
            if m.bit_count()!=1 or m&nonlinear_support:continue
            x=m.bit_length()-1
            if u not in qs and x not in qs and o!='HMR':continue
            rest=p^frozenset((m,))
            if any(z.bit_count()>2 for z in rest):continue
            # Potentially remove a nonlinear *target* or materialize a control.
            priority=(int(x!=t and u not in qs),sum(z.bit_count()==2 for z in rest),len(rest),u,x)
            options.append((priority,u,x))
    return [(u,x) for _,u,x in sorted(options)[:limit]]

def advance(c,g,depth,n,cap,degree,pivot_limit,max_pivots,random_bit=None):
    try:
        nxt,ops=direct(c,g,depth,cap,degree,n,random_bit)
        best=(nxt,ops,[],score(nxt,ops))
        # A rechart can reduce an expensive materialization, even when direct
        # synthesis works. Cheap direct operations do not justify searching.
        if cost(ops)==0 or depth or not max_pivots:return best[:3]
    except Unsupported as exc:
        failure=str(exc);best=None
        if depth or not max_pivots:raise
    frontier=[(c,[],[])];visited={tuple(sorted(c.relations))}
    for _ in range(max_pivots):
        nxt_frontier=[]
        for cur,all_ops,steps in frontier:
            for u,x in pivot_options(cur,g,pivot_limit):
                try:
                    nc,po=pivot(cur,u,x,cap,degree,n)
                except Unsupported:continue
                key=(nc.slots,tuple((v,tuple(sorted(p))) for v,p in sorted(nc.relations.items())))
                if key in visited:continue
                visited.add(key)
                new_steps=steps+[(nc,po)]
                try:
                    nxt,go=direct(nc,g,depth,cap,degree,n,random_bit)
                    val=score(nxt,all_ops+po+go)
                    if best is None or val<best[3]:best=nxt,go,new_steps,val
                except Unsupported:pass
                nxt_frontier.append((nc,all_ops+po,new_steps))
        if best is not None:break
        frontier=sorted(nxt_frontier,key=lambda z:score(z[0],z[1]))[:pivot_limit]
        if not frontier:break
    if best is None:raise Unsupported(failure)
    return best[:3]

def compile_chart(n,initial,operations,*,slots=None,boundaries=(),cap=128,max_degree=3,pivot_limit=6,max_pivots=2,partial=False,random_base=None,advance_fn=None):
    """Compile contiguous regions under one carried chart. No decode at cuts.
    If partial=True, stop before a rejected *unconditional cut* only.
    The certified prefix is never presented as a complete candidate.
    """
    if type(n)!=int or n<2 or not initial or len(initial)>=n or not 1<=cap<=1024 or not 1<=max_degree<=6 or not 0<=max_pivots<=4 or not 1<=pivot_limit<=32:raise ValueError('bounds')
    rel={q:frozenset(p) for q,p in initial.items()}
    if any(type(q)!=int or not 0<=q<n for q in rel):raise ValueError('omitted label')
    c=Chart.make(slots if slots is not None else [q for q in range(n) if q not in rel],rel)
    validate(c,n,cap,max_degree);start=c.serialize()
    if random_base is not None:
        if type(random_base)!=int or random_base<0 or any(v is not None and v>=random_base for g in operations for v in g[2:]):raise ValueError('random reservoir overlaps logical classical state')
    depth=0;out=[];trace=[];cuts=[];counts=Counter();stop=None;reservoir=[]
    wanted=set(boundaries)
    if any(type(i)!=int or i<0 or i>len(operations) for i in wanted):raise ValueError('cut')
    if 0 in wanted:cuts.append([0,0,start])
    # The last balanced checkpoint supports rollback of an unfinished guard.
    safe=(0,0,0,c,0,counts.copy(),0)
    for i,raw in enumerate(operations):
        g=gate(raw,n)
        rb=random_base+i if random_base is not None and g[0]=='HMR' else None
        try:nc,ops,steps=(advance_fn or advance)(c,g,depth,n,cap,max_degree,pivot_limit,max_pivots,rb)
        except Unsupported as e:
            if not partial:raise
            stop=str(e);break
        for pc,po in steps:
            out.extend(po);trace.append(['pivot',i,len(out),pc.serialize()]);counts['pivots']+=1;c=pc
        if rb is not None and g[0]=='HMR' and g[1][0] in c.relations:
            reservoir.append([i,rb,g[2]])
        out.extend(ops)
        # Sparse trace: chart is serialized only if the coordinate graph changes.
        change=nc.serialize() if nc.slots!=c.slots or nc.relations!=c.relations else None
        trace.append(['gate',i,len(out),change]);c=nc
        depth+=(g[0]=='PUSH_CONDITION')-(g[0]=='POP_CONDITION')
        if depth<0:raise ValueError('guard underflow')
        counts['nonlinear_steps']+=int(any(m.bit_count()>1 for p in c.relations.values() for m in p))
        if i+1 in wanted and not depth:cuts.append([i+1,len(out),c.serialize()])
        if not depth:safe=(i+1,len(out),len(trace),c,len(cuts),counts.copy(),len(reservoir))
    if stop is not None or depth:
        if not partial:raise Unsupported('unbalanced source conditions')
        k,l,t,c,cc,counts,rr=safe;out=out[:l];trace=trace[:t];cuts=cuts[:cc];reservoir=reservoir[:rr];complete=False;stop=stop or 'unbalanced source conditions'
    else:k=len(operations);complete=True
    return dict(schema=1,random_base=random_base,reservoir=reservoir,width=len(c.slots),initial=start,final=c.serialize(),operations=out,trace=trace,cuts=cuts,source_steps=k,complete=complete,stop=stop,
                emitted_costed=cost(out),source_costed=cost(operations[:k]),entry_decode_costed=chart_decode_cost(Chart.make(start['slots'],{q:frozenset(p) for q,p in start['relations']})),
                exit_decode_costed=chart_decode_cost(c),pivots=counts['pivots'],nonlinear_steps=counts['nonlinear_steps'])

def from_affine_rows(n,rows,*,rank,preferred=()):
    """Exact Gaussian elimination on proved zero-affine source equations.
    Bit n is the constant. Return a chart of requested rank, never infer
    constraints from samples. Independent verification checks row membership.
    """
    if not 1<=rank<n or any(type(m)!=int or m<0 or m.bit_length()>n+1 for m in rows):raise ValueError('row bounds')
    a=list(set(rows)-{0});piv=[];i=0
    order=list(dict.fromkeys([q for q in preferred if 0<=q<n]+list(range(n))))
    for q in order:
        bit=1<<q;j=next((j for j in range(i,len(a)) if a[j]&bit),None)
        if j is None:continue
        a[i],a[j]=a[j],a[i]
        for j in range(len(a)):
            if j!=i and a[j]&bit:a[j]^=a[i]
        piv.append(q);i+=1
        if i==rank:break
    if i!=rank:raise Unsupported('insufficient affine rank')
    if any(m==(1<<n) for m in a):raise ValueError('inconsistent affine rows')
    return {q:[(1<<v) if v!=n else 0 for v in ids(a[j]^(1<<q))] for j,q in enumerate(piv)}
