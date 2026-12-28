"""Certified affine phase-polynomial synthesis, with bounded exact parity search.

A block of monomial Clifford gates and diagonal rotations acts, projectively,
by |x> -> exp(i sum_m a_m parity(m & x)) |A x + b>. Track A, b and
all *signed* exact rational + rational-pi coefficients. Synthesis walks the
space of invertible binary bases, emitting each phase when its parity is a
row, then targets A directly. No clean-ancilla assumptions or state pruning.
"""
from collections import deque
from dataclasses import dataclass
from .continuous_heisenberg import PhaseAngle, compile_continuous
from .rolling_pauli_frame import _depth
from .pauli_subspace_compiler import resource_proxy

@dataclass(frozen=True)
class AffinePhase:
    rows: tuple
    shift: int
    phases: tuple

_MONOMIAL = {'CX','CNOT','SWAP','X','Z','S','SDG','CZ','R'}

def _eligible(row):
    return row[0] in _MONOMIAL and (row[0]!='R' or row[1]==0)

def phase_signature(n, program):
    """Independent symbolic replay of a monomial block, ignoring scalar phase."""
    if type(n) is not int or not 1<=n<=256: raise ValueError('width')
    program=tuple(program)
    compile_continuous(n,program,fold=False) # validate grammar & wires
    rows=[1<<i for i in range(n)]; shift=0; phases={}
    def add(mask, a):
        if mask:
            phases[mask]=phases.get(mask,PhaseAngle())+a
            if phases[mask]==PhaseAngle(): del phases[mask]
    for op,*w in program:
        if op in ('CX','CNOT'):
            c,t=w;rows[t]^=rows[c];shift^=((shift>>c)&1)<<t
        elif op=='SWAP':
            c,t=w;rows[c],rows[t]=rows[t],rows[c]
            if ((shift>>c)^(shift>>t))&1:shift^=(1<<c)|(1<<t)
        elif op=='X':shift^=1<<w[0]
        else:
            if op=='R' and w[0]==0:
                z=w[1]; a=w[2] if isinstance(w[2],PhaseAngle) else PhaseAngle.radians(w[2]); terms=((z,a),)
            elif op in ('Z','S','SDG'):terms=((1<<w[0],PhaseAngle.pi({'Z':2,'S':1,'SDG':-1}[op],2)),)
            elif op=='CZ':
                c,t=w;h=PhaseAngle.pi(1,2)
                terms=((1<<c,h),(1<<t,h),((1<<c)|(1<<t),-h))
            else:raise ValueError('nonmonomial gate')
            for z,a in terms:
                m=0
                for i in _bits(z):m^=rows[i]
                add(m,-a if (z&shift).bit_count()&1 else a)
    return AffinePhase(tuple(rows),shift,tuple(sorted(phases.items())))

def _bits(x):
    while x:
        lo=x&-x;yield lo.bit_length()-1;x^=lo

def _coord_solver(rows):
    piv={}
    for i,r in enumerate(rows):
        y=1<<i
        while r:
            k=r.bit_length()-1
            if k not in piv:piv[k]=(r,y);break
            p,q=piv[k];r^=p;y^=q
        else:raise ArithmeticError('singular affine chart')
    def solve(x):
        y=0
        while x:
            k=x.bit_length()-1;p,q=piv[k];x^=p;y^=q
        return y
    return solve

def _terminal(rows,target,order):
    """Row-XOR path from current invertible chart directly to output chart."""
    # Relative map M=target*current^-1. Reduce M to I, then reverse gates.
    solve=_coord_solver(rows);work=[solve(x) for x in target];g=[];n=len(rows)
    def toggle(c,t):work[t]^=work[c];g.append((c,t))
    locked=set()
    for i in order:
        if not (work[i]>>i)&1:
            j=min((j for j in range(n) if j not in locked and (work[j]>>i)&1),key=lambda j:(work[j].bit_count(),j))
            # Adding a suitable row suffices; no mandatory 3-CX swap.
            toggle(j,i)
        for j in range(n):
            if j!=i and (work[j]>>i)&1:toggle(i,j)
        locked.add(i)
    if work!=[1<<i for i in range(n)]:raise ArithmeticError('linear reduction')
    return tuple(reversed(g))

def _terminal_best(rows,target):
    if tuple(rows)==tuple(target):return ()
    n=len(rows);natural=tuple(range(n));reverse=natural[::-1]
    return min((_terminal(rows,target,order) for order in (natural,reverse)),key=len)

def _emit_path(sig,path):
    rows=[1<<i for i in range(len(sig.rows))];pending=dict(sig.phases);out=[]
    def emit():
        for i,m in enumerate(rows):
            if m in pending:out.append(('R',0,1<<i,pending.pop(m)))
    emit()
    for c,t in path:
        rows[t]^=rows[c];out.append(('CX',c,t));emit()
    if pending or tuple(rows)!=sig.rows:raise ArithmeticError('incomplete phase path')
    out.extend(('X',i) for i in _bits(sig.shift))
    return tuple(out)

def _exact_path(sig,cap):
    """Shortest CX path in the affine phase state graph if search completes."""
    n=len(sig.rows);identity=tuple(1<<i for i in range(n));weights={m:1<<i for i,(m,_) in enumerate(sig.phases)}
    all_phases=(1<<len(weights))-1
    def covered(rows):return sum(weights.get(m,0) for m in rows)
    start=(identity,covered(identity));goal=(sig.rows,all_phases)
    parent={start:None};q=deque([start]);expanded=0
    while q:
        u=q.popleft()
        if u==goal:
            path=[]
            while parent[u] is not None:u,g=parent[u];path.append(g)
            return tuple(reversed(path)),expanded
        expanded+=1
        for c in range(n):
            for t in range(n):
                if c==t:continue
                a=list(u[0]);a[t]^=a[c];v=(tuple(a),u[1]|weights.get(a[t],0))
                if v not in parent:
                    if len(parent)>=cap:return None,expanded
                    parent[v]=(u,(c,t));q.append(v)
    raise ArithmeticError('unreachable affine phase target')

def _greedy_path(sig,mode):
    rows=[1<<i for i in range(len(sig.rows))];pending={m for m,_ in sig.phases};n=len(rows);path=[]
    pending.difference_update(rows);target=sig.rows
    while pending:
        solve=_coord_solver(rows)
        coords={m:solve(m) for m in pending}
        # Prioritize near-term targets but examine multiple distinct parities.
        nearest=sorted(pending,key=lambda m:(coords[m].bit_count(),m))[:12]
        best=None
        for m in nearest:
            support=tuple(_bits(coords[m]));
            for t in support:
                for reverse in (False,True):
                    controls=[i for i in support if i!=t]
                    if reverse:controls.reverse()
                    candidate=list(rows);hit=set();steps=[]
                    for c in controls:
                        candidate[t]^=candidate[c];steps.append((c,t))
                        if candidate[t] in pending:hit.add(candidate[t])
                    remaining=pending-hit
                    if not hit:raise ArithmeticError('parity construction')
                    nxt=_coord_solver(candidate)
                    next_cost=min((nxt(r).bit_count()-1 for r in remaining),default=0)
                    # penalize final-map displacement, not just immediate cost
                    terminal_proxy=sum(max(0,nxt(r).bit_count()-1) for r in target)
                    if mode=='near':rank=(len(steps),-len(hit),next_cost,terminal_proxy)
                    elif mode=='target':rank=(4*len(steps)+2*next_cost+terminal_proxy,-len(hit),len(steps))
                    else:rank=(4*len(steps)-3*len(hit)+next_cost,terminal_proxy,len(steps))
                    key=(rank,m,t,reverse)
                    if best is None or key<best[0]:best=(key,candidate,steps,hit)
        _,rows,steps,hit=best;path.extend(steps);pending-=hit
    path.extend(_terminal_best(rows,target))
    return tuple(path)

def synthesize_affine_phase(n,program,*,exact_cap=100_000):
    """Projectively exact routes, including exact CX optimum for tiny blocks.

    Search graph is limited to the supported affine/CX library. Optimality is
    only claimed within that library (not arbitrary quantum gates).
    """
    program=tuple(program)
    if type(exact_cap) is not int or not 0<=exact_cap<=500_000:raise ValueError('search cap')
    sig=phase_signature(n,program);opts={'literal':program};expanded=0;optimal=None
    # Compress untouched physical wires before any search.
    active=sorted({i for op,*w in program for i in (_bits(w[1]) if op=='R' else w)})
    if not active:return {'options':opts,'signature':sig,'expanded':0,'optimal_cx':0}
    # Disconnected interaction components are tensor factors. They can be
    # optimized independently even when the total register is wide.
    links={i:{i} for i in active}
    for op,*w in program:
        support=set(_bits(w[1])) if op=='R' else set(w)
        for i in support:links[i].update(support)
    groups=[];unseen=set(active)
    while unseen:
        component={min(unseen)};queue=list(component)
        while queue:
            more=links[queue.pop()]-component;component.update(more);queue.extend(more)
        unseen-=component;groups.append(component)
    if len(groups)>1:
        combined={'factor_cx':[],'factor_depth':[]};caps=exact_cap//len(groups);expanded=0
        for component in groups:
            sub=tuple(row for row in program if (set(_bits(row[2])) if row[0]=='R' else set(row[1:])) & component)
            result=synthesize_affine_phase(n,sub,exact_cap=caps);expanded+=result['expanded']
            for k,mode in (('factor_cx','cx'),('factor_depth','depth')):
                combined[k].extend(min(result['options'].values(),key=lambda rows:_cost(rows,mode)))
        for k,rows in combined.items():
            candidate=tuple(rows)
            if phase_signature(n,candidate)!=sig:raise ArithmeticError('tensor factor certificate mismatch')
            opts[k]=candidate
        # No global optimum claimed: cross-factor ancilla borrowing not searched.
        return {'options':opts,'signature':sig,'expanded':expanded,'optimal_cx':None}
    if len(active)>24 or len(sig.phases)>256:return {'options':opts,'signature':sig,'expanded':0,'optimal_cx':None}
    def pack(mask):return sum(1<<j for j,i in enumerate(active) if mask>>i&1)
    small=AffinePhase(tuple(pack(sig.rows[i]) for i in active),pack(sig.shift),tuple((pack(m),a) for m,a in sig.phases))
    def lift(rows):
        return tuple(('R',0,sum(1<<active[i] for i in _bits(w[1])),w[2]) if op=='R' else (op,*(active[i] for i in w)) for op,*w in rows)
    inverse=_coord_solver(small.rows)
    reversed_sig=AffinePhase(tuple(inverse(1<<i) for i in range(len(active))),0,
                             tuple(sorted((inverse(m),a) for m,a in small.phases)))
    for mode in ('near','target','coverage'):
        for backwards in (False,True):
            path=_greedy_path(reversed_sig if backwards else small,mode)
            if backwards:path=tuple(reversed(path))
            candidate=lift(_emit_path(small,path))
            if phase_signature(n,candidate)!=sig:raise ArithmeticError('phase certificate mismatch')
            opts[mode+('_backward' if backwards else '')]=candidate
    if exact_cap and len(active)<=4 and (len(active)<4 or len(sig.phases)<=6):
        path,expanded=_exact_path(small,exact_cap)
        if path is not None:
            candidate=lift(_emit_path(small,path))
            if phase_signature(n,candidate)!=sig:raise ArithmeticError('exact phase certificate mismatch')
            opts['exact']=candidate;optimal=len(path)
    return {'options':opts,'signature':sig,'expanded':expanded,'optimal_cx':optimal}

def _cost(rows,mode):
    # All generated R gates are single-wire; literal input may be wide.
    from .reconciled_full_unitary import _proxy
    return _proxy(rows,mode)

def affine_phase_candidates(n,program,*,exact_cap=25_000,max_block=256):
    """Maximal monomial sections, no cut across nonmonomial operations."""
    program=tuple(program);compile_continuous(n,program,fold=False)
    if type(max_block) is not int or not 1<=max_block<=4096:raise ValueError('block cap')
    out={'cx':[],'depth':[]};records=[];i=0
    while i<len(program):
        if not _eligible(program[i]):
            for rows in out.values():rows.append(program[i])
            i+=1;continue
        j=i+1
        while j<len(program) and j-i<max_block and _eligible(program[j]):j+=1
        block=program[i:j]
        # Tiny trivial blocks can never reduce CX.
        if len(block)==1 and resource_proxy(block)[0]==0:
            for rows in out.values():rows.extend(block)
        else:
            result=synthesize_affine_phase(n,block,exact_cap=exact_cap)
            rec={'start':i,'stop':j,'optimal_cx':result['optimal_cx'],'expanded':result['expanded']}
            for m,rows in out.items():
                route,pick=min(result['options'].items(),key=lambda kv:_cost(kv[1],m))
                rows.extend(pick);rec[m]={'route':route,'before':_cost(block,m),'after':_cost(pick,m)}
            records.append(rec)
        i=j
    return {f'affine_{m}':{'program':tuple(rows),'blocks':tuple(records),'proxy':resource_proxy(rows)} for m,rows in out.items()}
