"""Simultaneous nonlinear chart pivots with exact conditional permutation synthesis.

For two omitted coordinates, strip offsets independent of the two proposed
physical coordinates.  Each retained-control assignment must induce a
bijective two-bit linear map. Search the finite group of conditional linear
maps (at most two independent invariant controls) with lexicographic cost.
No borrowed quantum storage or hidden full-width materialization.
"""
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations
from .omega_chart_compiler import (Chart, validate, direct, advance, score,
    replace_var, Unsupported, cost, emit_xor, mul, ids)

def lin(g,v):
    a,b=v&1,(v>>1)&1
    if g==0:b^=a
    elif g==1:a^=b
    else:a,b=b,a
    return a|(b<<1)

@lru_cache(maxsize=3)
def group_paths(k):
    if not 0<=k<=2:raise ValueError('control bound')
    # A matrix is encoded by packed images of basis vectors 1 and 2.
    start=(1|(2<<2),)*(1<<k);paths={start:(0,0,())};todo=[(0,0,start)]
    while todo:
        c,l,s=heappop(todo)
        if paths[s][:2]!=(c,l):continue
        for g in range(3):
            for control in range(-1,k):
                t=tuple((lin(g,v&3)|(lin(g,v>>2)<<2)) if control<0 or (a>>control)&1 else v for a,v in enumerate(s))
                val=(c+int(control>=0),l+1)
                if t not in paths or val<paths[t][:2]:
                    paths[t]=(*val,paths[s][2]+((g,control),))
                    heappush(todo,(*val,t))
    return paths

def truth_anf(vals,controls):
    vals=list(vals)
    for i in range(len(controls)):
        for j in range(len(vals)):
            if j>>i&1:vals[j]^=vals[j^(1<<i)]
    return frozenset(sum(1<<controls[i] for i in range(len(controls)) if m>>i&1) for m,v in enumerate(vals) if v)

def data(p,x,z):
    xm,zm=1<<x,1<<z
    cols=[[],[]];rest=[]
    for m in p:
        d=m&(xm|zm)
        if not d:rest.append(m)
        elif d==xm:cols[0].append(m^xm)
        elif d==zm:cols[1].append(m^zm)
        else:raise Unsupported('nonlinear internal pair')
    return tuple(map(frozenset,cols)),frozenset(rest)

def val(p,m):return sum(t&m==t for t in p)&1

def exchange(c,uv,xz,cap,degree,n):
    u,v=uv;x,z=xz
    if u==v or x==z or any(q not in c.relations for q in uv) or any(q not in c.loc for q in xz):raise Unsupported('pair partition')
    (ux,uz),a=data(c.relations[u],x,z);(vx,vz),b=data(c.relations[v],x,z)
    control_mask=0
    for p in (ux,uz,vx,vz):
        for m in p:control_mask|=m
    controls=tuple(ids(control_mask))
    if len(controls)>2 or any(q in xz or q not in c.loc for q in controls):raise Unsupported('conditional pivot control bound')
    mats=[];invs=[]
    for k in range(1<<len(controls)):
        m=sum(1<<q for i,q in enumerate(controls) if k>>i&1)
        p=val(ux,m)|(val(vx,m)<<1);r=val(uz,m)|(val(vz,m)<<1)
        if not p or not r or p==r:raise Unsupported('conditional singular matrix')
        mats.append(p|(r<<2));perm=[0,p,r,p^r];invs.append((perm.index(1),perm.index(2)))
    if len(set(mats))==1:raise Unsupported('not a nonlinear conditional pivot')
    path=group_paths(len(controls)).get(tuple(mats))
    if path is None:raise Unsupported('conditional group unreachable')
    sx,sz=c.loc[x],c.loc[z];ops=[]
    for g,i in path[2]:
        if i<0:ops.append((('CX' if g<2 else 'SWAP'),(sx,sz) if g!=1 else (sz,sx),None,None))
        else:ops.append((('CCX' if g<2 else 'CSWAP'),(c.loc[controls[i]],sx,sz) if g!=1 else (c.loc[controls[i]],sz,sx),None,None))
    ops+=emit_xor(a,sx,c.loc,None)+emit_xor(b,sz,c.loc,None)
    U=frozenset((1<<u,))^a;V=frozenset((1<<v,))^b
    inverses=[]
    for j in range(2):
        l=truth_anf([(s[0]>>j)&1 for s in invs],controls)
        r=truth_anf([(s[1]>>j)&1 for s in invs],controls)
        inverses.append(mul(l,U,cap)^mul(r,V,cap))
    rel={q:replace_var(replace_var(p,x,inverses[0],cap),z,inverses[1],cap) for q,p in c.relations.items() if q not in uv}
    rel.update(zip(xz,inverses));slots=list(c.slots);slots[sx]=u;slots[sz]=v
    nc=Chart.make(slots,rel);validate(nc,n,cap,degree)
    return nc,ops

def options(c,g,limit=24):
    """Prioritize interacting nonlinear pairs and source operands."""
    operands=set(g[1]);ls=[]
    for u,v in combinations(sorted(c.relations),2):
        p,r=c.relations[u],c.relations[v]
        # At least one data coordinate must have a nonconstant derivative.
        ns=set(q for m in p|r if m.bit_count()>1 for q in ids(m))
        if not ns:continue
        sa=set(q for m in p for q in ids(m));sb=set(q for m in r for q in ids(m))
        ss=sorted((sa|sb)&set(c.loc))
        for x,z in combinations(ss,2):
            if not (x in ns or z in ns) or not ({u,v,x,z}&operands):continue
            if (x not in sa and z not in sa) or (x not in sb and z not in sb):continue
            ls.append((len({u,v,x,z}-operands),len(sa|sb),u,v,x,z))
    for _,__,u,v,x,z in sorted(ls)[:limit]:yield (u,v),(x,z)

def advance_block(c,g,depth,n,cap,degree,pivot_limit,max_pivots,random_bit=None):
    failure=None
    try:
        nxt,ops,steps=advance(c,g,depth,n,cap,degree,pivot_limit,max_pivots,random_bit)
        best=(nxt,ops,steps,score(nxt,[x for _,p in steps for x in p]+ops))
        if not best[3][1] or depth or not max_pivots:return best[:3]
    except Unsupported as exc:
        failure=exc;best=None
    if not depth and max_pivots:
        for uv,xz in options(c,g,max(24,pivot_limit*8)):
            try:
                nc,po=exchange(c,uv,xz,cap,degree,n)
                nxt,go=direct(nc,g,depth,cap,degree,n,random_bit)
                s=score(nxt,po+go)
                if best is None or s<best[3]:best=(nxt,go,[(nc,po)],s)
            except Unsupported:continue
    if best is None:raise failure or Unsupported('block pivot')
    return best[:3]
