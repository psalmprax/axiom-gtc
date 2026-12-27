"""Bounded exact ancilla-free CNOT network resynthesis.

Each maximal CX-only region is resynthesized in its independent wire banks.
All alternatives implement the same GF(2) matrix on arbitrary states; no
CCX operations are moved, and no new wires or measurement assumptions enter.
"""
from random import Random


def matrix(gates, width, offset=0):
    rows=[1<<i for i in range(width)]
    for op,a,b in gates:
        if op!='CX' or type(a) is not int or type(b) is not int or a==b or not offset<=a<offset+width or not offset<=b<offset+width:
            raise ValueError('invalid linear gate')
        rows[b-offset]^=rows[a-offset]
    return tuple(rows)


def transpose(rows):
    n=len(rows)
    return tuple(sum(((r>>j)&1)<<i for i,r in enumerate(rows)) for j in range(n))


def inverse(rows):
    n=len(rows);a=list(rows);b=[1<<i for i in range(n)]
    for j in range(n):
        k=next((k for k in range(j,n) if a[k]>>j&1),None)
        if k is None:raise ValueError('singular')
        a[j],a[k]=a[k],a[j];b[j],b[k]=b[k],b[j]
        for k in range(n):
            if k!=j and a[k]>>j&1:a[k]^=a[j];b[k]^=b[j]
    return tuple(b)


def _eliminate(rows,order,rng,pivot,triangular=False):
    n=len(rows);m=list(rows);ops=[];active=set(range(n))
    def cx(a,b):
        m[b]^=m[a];ops.append(('CX',a,b))
    for j in order:
        choices=[k for k in sorted(active) if m[k]>>j&1]
        if not choices:raise ValueError('singular')
        if pivot=='noswap' and j in choices:k=j
        elif pivot=='light':k=min(choices,key=lambda k:(m[k].bit_count()+3*(k!=j),k))
        else:k=min(choices,key=lambda k:(sum((m[i]^m[k]).bit_count()-m[i].bit_count() for i in range(n) if i!=k and m[i]>>j&1)+3*(k!=j),rng.random()))
        if k!=j:
            cx(j,k);cx(k,j);cx(j,k)
        for i in (sorted(active) if triangular else range(n)):
            if i!=j and m[i]>>j&1:cx(j,i)
        active.remove(j)
    if triangular:
        for j in reversed(order):
            for i in range(n):
                if i!=j and m[i]>>j&1:cx(j,i)
    if m!=[1<<i for i in range(n)]:raise ValueError('restore')
    return tuple(reversed(ops))


def resynthesize(gates,width,offset=0,*,seed=0,trials=64):
    if not 1<=width<=24 or not 1<=trials<=512:raise ValueError('bounds')
    rows=matrix(gates,width,offset);orig=tuple(gates);best=orig;rng=Random(seed)
    families=((rows,False,False),(transpose(rows),True,False),(inverse(rows),False,True),(transpose(inverse(rows)),True,True))
    identity=tuple(range(width))
    for t in range(trials):
        order=list(identity)
        if t==1:order.reverse()
        elif t>1:rng.shuffle(order)
        for a,tr,iv in families:
            for pivot in ('noswap','light','lookahead'):
                for triangular in (False,True):
                    x=_eliminate(a,order,rng,pivot,triangular)
                    if tr:x=tuple((op,b,a) for op,a,b in reversed(x))
                    if iv:x=x[::-1]
                    x=tuple((op,a+offset,b+offset) for op,a,b in x)
                    if len(x)<len(best):
                        if matrix(x,width,offset)!=rows:raise ValueError('linear resynthesis mismatch')
                        best=x
    return best


def commute_cancel(gates):
    """Cancel identical controlled-X gates across commuting intermediate gates."""
    out=[];removed=0
    for g0 in gates:
        g=tuple(g0)
        if not g or g[0] not in ('CX','CCX') or len(g)!=len(set(g)) or len(g)!=(3 if g[0]=='CX' else 4) or any(type(q) is not int or q<0 for q in g[1:]):raise ValueError('unsupported gate')
        canceled=False
        for i in range(len(out)-1,-1,-1):
            old=out[i]
            if old==g:
                out.pop(i);removed+=2;canceled=True;break
            if g[-1] in old[1:-1] or old[-1] in g[1:-1]:break
        if not canceled:out.append(g)
    return tuple(out),removed


def optimize(gates,n,*,seed=0,trials=32,min_run=3):
    """Strictly monotone candidate selection over independently mapped banks."""
    out=[];run=[];stats=[]
    def flush():
        if not run:return
        banks=[[] for _ in range(3)]
        for op,a,b in run:
            if a//n!=b//n:raise ValueError('cross-bank CX')
            banks[a//n].append((op,a,b))
        for i,g in enumerate(banks):
            if len(g)>=min_run:q=resynthesize(g,n,i*n,seed=seed+3*len(stats)+i,trials=trials)
            else:q=tuple(g)
            if matrix(q,n,i*n)!=matrix(g,n,i*n):raise ValueError('source mismatch')
            stats.append({'bank':i,'source':len(g),'selected':len(q)})
            out.extend(q)
        run.clear()
    for g in gates:
        if not g or len(g)!=(3 if g[0]=='CX' else 4) or any(type(q) is not int or not 0<=q<3*n for q in g[1:]) or len(set(g[1:]))!=len(g[1:]):raise ValueError('gate range or arity')
        if g[0]=='CX':run.append(tuple(g))
        elif g[0]=='CCX':flush();out.append(tuple(g))
        else:raise ValueError('unsupported gate')
    flush();h,removed=commute_cancel(out)
    return h,{'linear_regions':stats,'commute_canceled':removed,'trials_per_region':trials,'seed':seed}


def _commutes(a,b):
    """Independent controlled-X criterion on arbitrary Boolean states."""
    return a[-1] not in b[1:-1] and b[-1] not in a[1:-1]


def pack_nonlinear(gates, direction='right'):
    """Stable CX migration across CCX boundaries by exact commutation only.

    At each nonlinear gate, scan the pending linear region backwards. A CX
    can follow that CCX iff it commutes with it and every later non-migrating
    CX. Reverse traversal gives the corresponding leftward schedule. No
    controlled-X target/control overlap is treated as commuting, even if a
    more elaborate algebraic rewrite might exist.
    """
    if direction not in ('right','left'):raise ValueError('direction')
    original=tuple(map(tuple,gates));items=original if direction=='right' else original[::-1]
    out=[];pending=[];migrations=0
    for g in items:
        if not g or any(type(q) is not int or q<0 for q in g[1:]) or len(set(g[1:]))!=len(g[1:]):raise ValueError('gate range or arity')
        if g[0]=='CX' and len(g)==3:pending.append(g);continue
        if g[0]!='CCX' or len(g)!=4:raise ValueError('unsupported gate')
        stay=[];move=[]
        for x in reversed(pending):
            if _commutes(x,g) and all(_commutes(x,y) for y in stay):move.append(x)
            else:stay.append(x)
        out.extend(reversed(stay));out.append(g);pending=list(reversed(move));migrations+=len(move)
    out.extend(pending)
    result=tuple(out if direction=='right' else reversed(out))
    return result,{'direction':direction,'cx_crossings':migrations}
