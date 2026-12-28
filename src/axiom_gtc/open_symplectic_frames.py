"""Readout-specific open symplectic phase frames on noncommuting subspaces.

A block of Pauli axes with span dimension d and symplectic rank 2s can be
localized by a Clifford to d-s active wires. The chart and open diagonal
parity network are carried through subsequent rotations, and readouts are
transported with exact signs. A final frame need not be physically undone
for an observable query. Complete-unitary restoration is a different task.
"""
from dataclasses import dataclass
from functools import lru_cache
from .exact_frame_simulator import Pauli
from .rolling_pauli_frame import _apply,_undo,_canonical,_wires,rotation_charts
from .pauli_subspace_compiler import _independent,_pair_trial,resource_proxy
from .commuting_geometry import diagonalize_commuting
from .continuous_heisenberg import PhaseAngle as A
from .affine_phase_network import _coord_solver
from .intrinsic_phase_rank import stream_phase_signature,hybrid_fast_certificate
from .joint_observable_compiler import commuting_readout
from .reconciled_full_unitary import _proxy


def _rank_bits(vs):
    p={}
    for x in vs:
        while x:
            k=x.bit_length()-1
            if k not in p:p[k]=x;break
            x^=p[k]
    return len(p)


def _weight(p):return (p.x|p.z).bit_count()


def _short_words(work,n):
    # Sparse basis words and pairwise sums; bounded independently of rank.
    raw=sorted(work,key=lambda p:(_weight(p),p.x,p.z));pool={(p.x,p.z) for p in raw}
    for i,p in enumerate(raw[:16]):
        for q in raw[i+1:16]:pool.add((p.x^q.x,p.z^q.z))
    return sorted((Pauli(x,z,(x&z).bit_count()) for x,z in pool if x|z),key=lambda p:(_weight(p),p.x,p.z))[:24]


@lru_cache(maxsize=4096)
def localize_general(n,axes,*,mode='cx'):
    """Construct an exact signed minimal-support symplectic chart without
    enumerating a 2^rank Pauli span. Supports noncommuting rank up to 128.
    """
    if type(n) is not int or not 1<=n<=256 or not 1<=len(axes)<=256 or mode not in ('cx','depth'):raise ValueError('scope')
    if any(type(x) is not int or type(z) is not int or not 0<=x<1<<n or not 0<=z<1<<n for x,z in axes):raise ValueError('axes')
    work=_independent(axes,n);rank=len(work)
    if rank>128:raise ValueError('rank cap')
    gram=[sum(int(p.anticommutes(q))<<j for j,q in enumerate(work)) for p in work];symp_rank=_rank_bits(gram);assert symp_rank%2==0
    orig=[Pauli(x,z,(x&z).bit_count()) for x,z in axes];images=list(orig);chart=[];active=0;pairs=0
    def apply_gates(gates):
        nonlocal work,images
        chart.extend(gates);work=[_apply(p,gates) for p in work];images=[_apply(p,gates) for p in images]
    while work:
        pool=_short_words(work,n);pair=None;best=None
        # Ensure at least one anti witness even if shortlist misses it.
        seeds=[p for p in pool if any(p.anticommutes(q) for q in work)][:5]
        if not seeds:
            q0=next(((p,q) for i,p in enumerate(work) for q in work[i+1:] if p.anticommutes(q)),None)
            if q0:seeds=[q0[0]]
        for p in seeds:
            anti=[q for q in pool if p.anticommutes(q)][:5] or [next(q for q in work if p.anticommutes(q))]
            for q in anti:
                roots=list(_wires(p.x|p.z));roots=sorted({roots[0],roots[len(roots)//2],roots[-1],next(_wires((p.x&q.z)^(p.z&q.x)))})
                for root in roots:
                    gates=_pair_trial(p,q,root,n);score=_proxy(gates,mode);key=(score,len(gates),p.x,p.z,q.x,q.z,root)
                    if best is None or key<best:best=key;pair=(p,q,root,gates)
        if pair:
            p,q,root,gates=pair;work=_independent([(p.x,p.z),(q.x,q.z)]+[(r.x,r.z) for r in work],n);bit=1<<root
            if active&bit:raise ArithmeticError('pivot reused')
            apply_gates(gates)
            if work[0].x or work[0].z!=bit or work[1].x!=bit or work[1].z:raise ArithmeticError('pair chart')
            residual=[(v.x&~bit,v.z&~bit) for v in work[2:]];pairs+=1
        else:
            seed=pool[0];work=_independent([(seed.x,seed.z)]+[(r.x,r.z) for r in work],n);opts=rotation_charts(seed.x,seed.z);root,gates,_=min(opts,key=lambda x:_proxy(x[1],mode));bit=1<<root
            if active&bit:raise ArithmeticError('radical pivot reused')
            apply_gates(gates)
            if work[0].x or work[0].z!=bit or any(v.x&bit for v in work):raise ArithmeticError('radical chart')
            residual=[(v.x,v.z&~bit) for v in work[1:]]
        work=_independent(residual,n);active|=bit
    if pairs*2!=symp_rank or active.bit_count()!=rank-pairs:raise ArithmeticError('independent symplectic rank bound')
    if any((v.x|v.z)&~active or _apply(p,chart)!=v for p,v in zip(orig,images)):raise ArithmeticError('general chart replay')
    return {'chart':tuple(chart),'images':tuple(_canonical(p) for p in images),'rank':rank,'symplectic_rank':symp_rank,'active':active,'minimum_wires':rank-pairs}


def open_diagonal_walk(n,block,*,strategy='near'):
    """Visit required parities without returning to an arbitrary final chart.
    The output circuit equals a retained linear chart times the original
    diagonal unitary. Exact affine/phase certificate checks the full identity.
    """
    if strategy not in ('near','coverage','depth'):raise ValueError('strategy')
    block=tuple(block);sig=stream_phase_signature(n,block)
    if sig.shift or sig.rows!=tuple(1<<i for i in range(n)):raise ValueError('phase-only block')
    pending=dict(sig.phases);rows=[1<<i for i in range(n)];out=[];frame=[]
    def emit():
        for i,v in enumerate(rows):
            if v in pending:out.append(('R',0,1<<i,pending.pop(v)))
    emit()
    while pending:
        solve=_coord_solver(rows);coord={m:solve(m) for m in pending};best=None
        for m in sorted(pending,key=lambda m:(coord[m].bit_count(),m))[:12]:
            support=tuple(_wires(coord[m]));roots=support if len(support)<=12 else (support[0],support[-1])
            for root in roots:
                a=list(rows);hit=set();steps=[]
                for c in support:
                    if c==root:continue
                    a[root]^=a[c];steps.append(('CX',c,root))
                    if a[root] in pending:hit.add(a[root])
                if m not in hit:raise ArithmeticError('open parity')
                left=pending.keys()-hit;nxt=_coord_solver(a);future=min((nxt(v).bit_count()-1 for v in left),default=0)
                if strategy=='near':rank=(len(steps),-len(hit),future,root,m)
                elif strategy=='coverage':rank=(4*len(steps)-3*len(hit)+future,len(steps),root,m)
                else:rank=(len(steps)+future,len(steps),-len(hit),root,m)
                if best is None or rank<best[0]:best=(rank,steps)
        for g in best[1]:
            _,c,t=g;rows[t]^=rows[c];frame.append(g);out.append(g);emit()
    result=stream_phase_signature(n,out);frame_sig=stream_phase_signature(n,frame)
    expected=type(sig)(frame_sig.rows,0,sig.phases)
    if hybrid_fast_certificate(result)!=hybrid_fast_certificate(expected):raise ArithmeticError('open phase certificate')
    return tuple(out),tuple(frame)


@dataclass(frozen=True)
class _State:
    axes:tuple
    readouts:tuple
    program:tuple
    frame:tuple
    receipts:tuple


def _angles_for(block,mapped):
    return tuple(('R',x,z,a if s==1 else -a) for (_,a),((x,z),s) in zip(block,mapped))


def _readout_cost(obs,n):
    # Exact final readout chart has no CX for a single Pauli. Joint commuting
    # readouts need their actual compatible readout chart.
    rd=tuple(_canonical(p) for p in obs)
    return resource_proxy(commuting_readout(n,rd).gates)


def _rank(state,n,mode,lookahead):
    now=resource_proxy(state.program);f=state.axes[:lookahead];future=sum(max(0,_weight(p)-1) for p,a in f)
    if not state.axes:readout=_readout_cost(state.readouts,n)
    else:readout=(0,sum(p.x.bit_count()+(p.x&p.z).bit_count() for p in state.readouts))
    if mode=='cx':return (4*now[0]+2*future+4*readout[0],now[1]+readout[1],len(state.frame))
    return (3*now[0]+future+4*readout[0],now[1]+readout[1],len(state.frame))


def _apply_block(state,body,k,frame,keep,receipt):
    before=state.axes[k:];obs=state.readouts
    if keep:
        tail=tuple((_apply(p,frame),a) for p,a in before);rd=tuple(_apply(p,frame) for p in obs)
        return _State(tail,rd,state.program+body,state.frame+frame,state.receipts+(receipt,))
    return _State(before,obs,state.program+body+_undo(frame),state.frame,state.receipts+(receipt,))


def _candidate_blocks(n,state,mode,max_block):
    axes=state.axes;p,a=axes[0];(x,z),s=_canonical(p)
    # Literal single rotation is exact and avoids chart overhead.
    yield _apply_block(state,(('R',x,z,a if s==1 else -a),),1,(),True,{'kind':'literal','block':1})
    # Candidate open single charts, bounded by proxy and near-future support.
    options=rotation_charts(x,z);opts=[]
    for root,gates,shape in options:
        q=_apply(p,gates);(u,v),sg=_canonical(q)
        body=gates+(('R',u,v,a if sg==1 else -a),);future=sum(_weight(_apply(w,gates)) for w,_ in axes[1:5]);opts.append((resource_proxy(body)[0]+future,root,shape,gates,body))
    for _,root,shape,gates,body in sorted(opts)[:2]:
        for keep in (True,False):yield _apply_block(state,body,1,gates,keep,{'kind':'single_chart','block':1,'keep':keep})
    # Maximal contiguous commuting prefix; use open whole-phase network.
    j=1
    while j<min(len(axes),max_block) and all(not axes[j][0].anticommutes(w) for w,_ in axes[:j]):j+=1
    if j>=2:
        for k in sorted({j,min(4,j)}):
            chart,diag=diagonalize_commuting(n,[q for q,a in axes[:k]],mode=mode)
            local=_angles_for(axes[:k],tuple(_canonical(v) for v in diag))
            for strategy in ('near','coverage'):
                body,walk=open_diagonal_walk(n,local,strategy=strategy);frame=chart+walk
                yield _apply_block(state,chart+body,k,frame,True,{'kind':'open_commuting','block':k,'keep':True,'frame_gates':len(frame)})
    # Shared noncommuting algebra chart; rank can exceed R23's cap of four.
    for k in sorted({min(4,len(axes)),min(max_block,len(axes))}):
        if k<3:continue
        labels=tuple((q.x,q.z) for q,a in axes[:k]);support=0
        for x,z in labels:support|=x|z
        try:r=localize_general(n,labels,mode=mode)
        except ValueError:continue
        if r['minimum_wires']>=support.bit_count():continue
        # localize_general images were based on unsigned original axes;
        # apply full signed generators to preserve actual angle signs.
        chart=r['chart'];local=_angles_for(axes[:k],tuple(_canonical(_apply(q,chart)) for q,a in axes[:k]));body=chart+local
        for keep in (True,False):yield _apply_block(state,body,k,chart,keep,{'kind':'general_span','block':k,'keep':keep,'rank':r['rank'],'symplectic_rank':r['symplectic_rank'],'active_wires':r['minimum_wires'],'original_support':support.bit_count()})


def open_frame_compile(n,rotations,readouts,*,mode='cx',beam_width=3,max_block=12,lookahead=8,work_cap=12000):
    if type(n) is not int or not 1<=n<=256 or mode not in ('cx','depth') or type(beam_width) is not int or not 1<=beam_width<=8 or type(max_block) is not int or not 2<=max_block<=32 or type(lookahead) is not int or not 1<=lookahead<=32 or type(work_cap) is not int or not 1<=work_cap<=100000:raise ValueError('configuration')
    axes=[]
    for (x,z),a in rotations:
        if any(type(v) is not int or not 0<=v<1<<n for v in (x,z)):raise ValueError('axis')
        if x|z:axes.append((Pauli(x,z,(x&z).bit_count()),a if isinstance(a,A) else A.radians(a)))
    if len(axes)>4096:raise ValueError('rotation cap')
    rd=[]
    for (x,z),s in readouts:
        if s not in (-1,1) or any(type(v) is not int or not 0<=v<1<<n for v in (x,z)):raise ValueError('readout')
        rd.append(Pauli(x,z,(x&z).bit_count()+(2 if s<0 else 0)))
    if not rd:raise ValueError('missing readout')
    if any(p.anticommutes(q) for i,p in enumerate(rd) for q in rd[:i]):raise ValueError('noncommuting readouts')
    length=len(axes);states={0:[_State(tuple(axes),tuple(rd),(),(),())]};expanded=0
    for i in range(length):
        current=states.pop(i,[])
        for s in sorted(current,key=lambda x:_rank(x,n,mode,lookahead))[:beam_width]:
            for v in _candidate_blocks(n,s,mode,max_block):
                expanded+=1
                if expanded>work_cap:return {'admitted':False,'reason':'beam cap','expanded':expanded}
                j=length-len(v.axes);bucket=states.setdefault(j,[]);bucket.append(v)
                if len(bucket)>beam_width*3:states[j]=sorted(bucket,key=lambda x:_rank(x,n,mode,lookahead))[:beam_width]
    cand=states.get(length,[])
    if not cand:raise ArithmeticError('empty beam')
    # At the terminal boundary evaluate actual readout chart proxy.
    def final_key(v):
        chart=commuting_readout(n,tuple(_canonical(p) for p in v.readouts));return _proxy(v.program+tuple(chart.gates),mode)
    best=min(cand,key=final_key)
    if tuple(_apply(p,best.frame) for p in rd)!=best.readouts:raise ArithmeticError('terminal transported readout')
    return {'admitted':True,'program':best.program,'readouts':tuple(_canonical(p) for p in best.readouts),'frame':best.frame,'receipts':best.receipts,'expanded':expanded,'proxy':final_key(best)}
