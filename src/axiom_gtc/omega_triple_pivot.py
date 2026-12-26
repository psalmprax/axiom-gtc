"""Simultaneous three-coordinate conditional linear pivots.
Use the transvection commutator [E_ik,E_kj]=E_ij to implement two-control
row operations with no new quantum storage. Matrix-dependent offsets are
then applied and exact inverse coordinates retained in the chart.
"""
from itertools import combinations
from .omega_chart_compiler import Chart,validate,emit_xor,replace_var,mul,ids,Unsupported,advance,direct,score
from .omega_block_pivot import truth_anf,val,advance_block
def apply(cols,x):
    z=0
    for i,c in enumerate(cols):
        if x>>i&1:z^=c
    return z
def compose(a,b):return tuple(apply(a,c) for c in b)
I=(1,2,4)
def inverse(m):
    p=[apply(m,x) for x in range(8)]
    if len(set(p))!=8:raise Unsupported('singular triple pivot')
    return tuple(p.index(x) for x in I)
def row_path(m):
    r=[sum(((c>>j)&1)<<i for i,c in enumerate(m)) for j in range(3)];ops=[]
    for i in range(3):
        q=next((j for j in range(i,3) if r[j]>>i&1),None)
        if q is None:raise Unsupported('singular triple matrix')
        if q!=i:
            for a,b in [(q,i),(i,q),(q,i)]:r[b]^=r[a];ops.append((a,b))
        for j in range(3):
            if j!=i and r[j]>>i&1:r[j]^=r[i];ops.append((i,j))
    return ops[::-1]
def conditional_matrix(m,controls,slots):
    ops=[]
    def emit(a,b):
        if not controls:ops.append(('CX',(slots[a],slots[b]),None,None))
        elif len(controls)==1:ops.append(('CCX',(controls[0],slots[a],slots[b]),None,None))
        elif len(controls)==2:
            k=next(i for i in range(3) if i not in (a,b))
            # Temporal sequence A B A B gives target ^= c0*c1*source.
            A=('CCX',(controls[0],slots[a],slots[k]),None,None)
            B=('CCX',(controls[1],slots[k],slots[b]),None,None)
            ops.extend([A,B,A,B])
        else:raise Unsupported('control bound')
    for a,b in row_path(m):emit(a,b)
    return ops
def synthesis(mats,controls,slots):
    m0=mats[0];ops=conditional_matrix(m0,[],slots)
    if not controls:return ops
    d1=compose(mats[1],inverse(m0));ops+=conditional_matrix(d1,controls[:1],slots)
    if len(controls)==1:return ops
    d2=compose(mats[2],inverse(m0));ops+=conditional_matrix(d2,controls[1:],slots)
    rem=compose(mats[3],inverse(compose(d2,compose(d1,m0))))
    return ops+conditional_matrix(rem,controls,slots)
def exchange(c,uv,xs,cap,degree,n):
    if len(set(uv))!=3 or len(set(xs))!=3 or any(q not in c.relations for q in uv) or any(q not in c.loc for q in xs):raise Unsupported('partition')
    mask=sum(1<<x for x in xs);coef=[];offset=[];ctrl=0
    for u in uv:
        row=[set() for _ in xs];off=set()
        for m in c.relations[u]:
            v=m&mask
            if not v:off.add(m)
            elif v.bit_count()!=1:raise Unsupported('nonlinear internal triple')
            else:row[xs.index(v.bit_length()-1)].add(m^v);ctrl|=m^v
        coef.append(tuple(map(frozenset,row)));offset.append(frozenset(off))
    controls=tuple(ids(ctrl))
    if len(controls)>2 or any(q not in c.loc or q in xs for q in controls):raise Unsupported('triple control bound')
    mats=[];invs=[]
    for k in range(1<<len(controls)):
        v=sum(1<<q for i,q in enumerate(controls) if k>>i&1)
        m=tuple(sum(val(coef[j][i],v)<<j for j in range(3)) for i in range(3))
        mats.append(m);invs.append(inverse(m))
    if len(set(mats))==1:raise Unsupported('not conditional')
    loc=[c.loc[q] for q in xs];ops=synthesis(mats,[c.loc[q] for q in controls],loc)
    for off,t in zip(offset,loc):ops+=emit_xor(off,t,c.loc,None)
    U=[frozenset((1<<q,))^r for q,r in zip(uv,offset)]
    invs_poly=[]
    for i in range(3):
        e=frozenset()
        for j in range(3):e^=mul(truth_anf([(a[j]>>i)&1 for a in invs],controls),U[j],cap)
        invs_poly.append(e)
    rel={}
    for q,p in c.relations.items():
        if q in uv:continue
        for x,e in zip(xs,invs_poly):p=replace_var(p,x,e,cap)
        rel[q]=p
    rel.update(zip(xs,invs_poly));slots=list(c.slots)
    for i,q in zip(loc,uv):slots[i]=q
    nxt=Chart.make(slots,rel);validate(nxt,n,cap,degree);return nxt,ops
def advance_three(c,g,depth,n,cap,degree,pivot_limit,max_pivots,random_bit=None):
    try:
        nxt,ops,steps=advance_block(c,g,depth,n,cap,degree,pivot_limit,max_pivots,random_bit)
        best=(nxt,ops,steps,score(nxt,[x for _,p in steps for x in p]+ops))
        if not best[3][1] or depth or not max_pivots:return best[:3]
    except Unsupported as exc:failure=exc;best=None
    if not depth and max_pivots:
        ls=[];operand=set(g[1])
        for uv in combinations(sorted(c.relations),3):
            sup=set(q for u in uv for m in c.relations[u] for q in ids(m))
            if len(sup)>8 or not (set(uv)|sup)&operand:continue
            for xs in combinations(sorted(sup&set(c.loc)),3):
                if not any(m.bit_count()>1 and m&sum(1<<x for x in xs) for u in uv for m in c.relations[u]):continue
                ls.append((len((set(uv)|set(xs))-operand),uv,xs))
        for _,uv,xs in sorted(ls)[:max(6,pivot_limit*3)]:
            try:
                nc,po=exchange(c,uv,xs,cap,degree,n);nxt,go=direct(nc,g,depth,cap,degree,n,random_bit);s=score(nxt,po+go)
                if best is None or s<best[3]:best=(nxt,go,[(nc,po)],s)
            except Unsupported:continue
    if best is None:raise Unsupported('no triple chart transition')
    return best[:3]
