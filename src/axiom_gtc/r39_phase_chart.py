"""Reversible GF(2) dictionary learning and exact/heuristic parity tours.

Chart row updates are physical CNOTs. If row t is replaced by row t XOR
row c, the coordinate coefficient c toggles iff coefficient t is set.
A greedy step reducing total support is exact and reversible; every
checkpoint is lowered through closed local parity tours and the chart is
uncomputed. Select using actual CNOT/depth, not the support proxy.
"""
from functools import lru_cache
from .intrinsic_phase_rank import stream_phase_signature,fast_phase_certificate,_coefficients
from .continuous_heisenberg import PhaseAngle as A
from .pauli_subspace_compiler import diagonal_walk
from .r38_phase_portfolio import _cost
from .affine_phase_network import _bits


def _tour_cost(order,p):
    return sum((a^b).bit_count() for a,b in zip((p,)+tuple(order),tuple(order)+(p,)))


def _exact_tour(points,p):
    m=len(points)
    if not m:return ()
    @lru_cache(None)
    def dp(mask,last):
        if mask==(1<<last):return ((p^points[last]).bit_count(),(last,))
        prev=mask^(1<<last)
        return min((v+(points[i]^points[last]).bit_count(),path+(last,)) for i in _bits(prev) for v,path in (dp(prev,i),))
    _,path=min((v+(points[i]^p).bit_count(),path) for i in range(m) for v,path in (dp((1<<m)-1,i),))
    return tuple(points[i] for i in path)


def _nearest(points,p):
    todo=set(points);cur=p;out=[]
    while todo:
        v=min(todo,key=lambda x:((cur^x).bit_count(),x));todo.remove(v);out.append(v);cur=v
    return tuple(out)


def _insertion(points,p):
    out=[p,p]
    for v in sorted(points,key=lambda x:(-(x^p).bit_count(),x)):
        _,i=min(((out[i]^v).bit_count()+(v^out[i+1]).bit_count()-(out[i]^out[i+1]).bit_count(),i) for i in range(len(out)-1))
        out.insert(i+1,v)
    return tuple(out[1:-1])


def _improve(order,p):
    out=[p]+list(order)+[p]
    for _ in range(8):
        best=(0,0,0)
        for i in range(1,len(out)-2):
            a,b=out[i-1],out[i]
            for j in range(i+1,len(out)-1):
                c,d=out[j],out[j+1]
                gain=(a^b).bit_count()+(c^d).bit_count()-(a^c).bit_count()-(b^d).bit_count()
                if gain>best[0]:best=gain,i,j
        if not best[0]:break
        _,i,j=best;out[i:j+1]=reversed(out[i:j+1])
    return tuple(out[1:-1])


@lru_cache(maxsize=4096)
def _tour(points,p):
    # emitting singleton pivot phase at start costs no CNOT
    head=(p,) if p in points else ();points=tuple(sorted(set(points)-{p}))
    if len(points)<=8:return head+_exact_tour(points,p)
    candidates=(_improve(_nearest(points,p),p),_improve(_insertion(points,p),p))
    return head+min(candidates,key=lambda x:(_tour_cost(x,p),x))


def _groups(coeff,mode):
    pending=set(coeff);out=[]
    while pending:
        by={}
        for m in pending:
            for i in _bits(m):by.setdefault(i,[]).append(m)
        if mode=='coverage':i=max(by,key=lambda i:(len(by[i]),-i))
        elif mode=='reverse':i=max(by,key=lambda i:(len(by[i]),i))
        else:
            # Proxy shared support savings, explicitly not a physical cost.
            i=max(by,key=lambda i:(sum(m.bit_count()-1 for m in by[i]),len(by[i]),-i))
        group=tuple(by[i]);pending.difference_update(group);out.append((i,group))
    return out


def _emit(coeff,groups,reverse=False):
    out=[]
    for i,group in (groups[::-1] if reverse else groups):
        pivot=1<<i;cur=pivot
        for m in _tour(tuple(sorted(group)),pivot):
            for q in _bits(cur^m):out.append(('CX',q,i))
            angle=coeff[m] if isinstance(coeff[m],A) else A.pi(coeff[m],4)
            out.append(('R',0,pivot,angle));cur=m
        for q in _bits(cur^pivot):out.append(('CX',q,i))
    return tuple(out)


def _chart_candidates(n,coeff,steps):
    coords=dict(coeff);chart=[]
    for _ in range(steps):
        rows=[0]*n
        for j,m in enumerate(coords):
            for i in _bits(m):rows[i]|=1<<j
        count=[r.bit_count() for r in rows];best=(1,0,0)
        for t in range(n):
            if not count[t]:continue
            for c in range(n):
                if c==t:continue
                g=2*(rows[c]&rows[t]).bit_count()-count[t]
                if g>best[0]:best=g,c,t
        if best[0]<=1:break
        _,c,t=best
        coords={m^(((m>>t)&1)<<c):k for m,k in coords.items()}
        chart.append(('CX',c,t))
        if len(chart)%8==0:yield tuple(chart),dict(coords)
    if chart and len(chart)%8:yield tuple(chart),dict(coords)


def synthesize_phase_chart(n,program,*,chart_steps=64):
    if type(n) is not int or not 1<=n<=256 or not 0<=chart_steps<=128:raise ValueError('scope')
    program=tuple(program);sig=stream_phase_signature(n,program)
    if sig.shift or sig.rows!=tuple(1<<i for i in range(n)):raise ValueError('diagonal law only')
    coeff=_coefficients(sig.phases)
    if len(coeff)>512:raise ValueError('parity count cap')
    proof=fast_phase_certificate(sig);base=diagonal_walk(tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(coeff.items())))
    options={'r38_walk':dict(circuit=base,cost=_cost(n,base))}
    for chart,c in [((),coeff)]+list(_chart_candidates(n,coeff,chart_steps)):
        for mode in ('coverage','reverse','weight'):
            groups=_groups(c,mode)
            for rev in (False,True):
                body=_emit(c,groups,rev);candidate=chart+body+chart[::-1];name=f'chart{len(chart)}-{mode}-{int(rev)}'
                cost=_cost(n,candidate)
                # Retain exact frontier candidates only; verify before any publication.
                if any(all(a<=b for a,b in zip(r['cost'],cost)) for r in options.values()):continue
                if fast_phase_certificate(stream_phase_signature(n,candidate))!=proof:raise ArithmeticError('independent phase law replay')
                options[name]=dict(circuit=candidate,cost=cost)
    frontier=tuple(k for k,v in options.items() if not any(all(a<=b for a,b in zip(u['cost'],v['cost'])) and u['cost']!=v['cost'] for u in options.values()))
    return dict(frontier=frontier,options=options)


def _continuous_cost(n,program):
    cx=rot=0;ready=[0]*n
    for op,*w in program:
        if op=='CX':q=tuple(w);cx+=1
        elif op=='R' and w[0]==0 and w[1].bit_count()==1:q=(w[1].bit_length()-1,);rot+=1
        else:raise ValueError('local CNOT and continuous phase grammar')
        d=max(ready[i] for i in q)+1
        for i in q:ready[i]=d
    return (rot,cx,max(ready,default=0))


def synthesize_continuous_chart(n,program,*,chart_steps=64):
    """Exact symbolic parity-rotation law, no quantization or pi/4 assumption."""
    if type(n) is not int or not 1<=n<=256 or not 0<=chart_steps<=128:raise ValueError('scope')
    program=tuple(program);sig=stream_phase_signature(n,program)
    if sig.shift or sig.rows!=tuple(1<<i for i in range(n)):raise ValueError('diagonal law only')
    coeff=dict(sig.phases)
    if len(coeff)>512:raise ValueError('parity count cap')
    base=diagonal_walk(tuple(('R',0,m,a) for m,a in sorted(coeff.items())))
    if stream_phase_signature(n,base)!=sig:raise ArithmeticError('independent source phase check')
    options={'r38_walk':dict(circuit=base,cost=_continuous_cost(n,base))}
    for chart,c in [((),coeff)]+list(_chart_candidates(n,coeff,chart_steps)):
        for mode in ('coverage','reverse','weight'):
            groups=_groups(c,mode)
            for rev in (False,True):
                body=_emit(c,groups,rev);candidate=chart+body+chart[::-1];name=f'chart{len(chart)}-{mode}-{int(rev)}';cost=_continuous_cost(n,candidate)
                if any(all(a<=b for a,b in zip(r['cost'],cost)) for r in options.values()):continue
                if stream_phase_signature(n,candidate)!=sig:raise ArithmeticError('independent continuous signature')
                options[name]=dict(circuit=candidate,cost=cost)
    frontier=tuple(k for k,v in options.items() if not any(all(a<=b for a,b in zip(u['cost'],v['cost'])) and u['cost']!=v['cost'] for u in options.values()))
    return dict(frontier=frontier,options=options)
