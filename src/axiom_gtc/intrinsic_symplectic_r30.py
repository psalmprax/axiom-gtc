"""Intrinsic phase-rank synthesis inside bounded transported Clifford windows.

Only commuting runs are diagonalized. Noncommuting rotation ordering is
preserved, and signed charts are reconciled at the terminal boundary. This
is projective full-unitary synthesis; exact T minima are scoped to each
admitted phase component, not an unrestricted circuit-wide T minimum.
"""
from .continuous_heisenberg import compile_continuous,PhaseAngle as A
from .rolling_pauli_frame import _apply,_undo,_canonical
from .exact_frame_simulator import Pauli
from .clifford_reconciliation import CLIFFORD,reconcile_clifford,signed_tableau
from .commuting_geometry import diagonalize_commuting
from .affine_phase_network import affine_phase_candidates,_eligible
from .intrinsic_phase_rank import intrinsic_hybrid_synthesis
from .modular_phase_geometry import _split
from .reconciled_full_unitary import _proxy


def _odd_count(rows):
    t=other=0
    for row in rows:
        if row[0]!='R':continue
        a=row[3] if isinstance(row[3],A) else A.radians(row[3]);k,res=_split(a)
        if res!=A():other+=1
        elif k&1:t+=1
    return other,t


def _key(p,mode):return (_odd_count(p),_proxy(p,'cx')) if mode=='t' else _proxy(p,mode)


def intrinsic_affine_candidates(n,program,*,block_cap=512,state_cap=1<<22):
    p=tuple(program);compile_continuous(n,p,fold=False)
    if type(block_cap) is not int or not 1<=block_cap<=4096:raise ValueError('block cap')
    out={m:[] for m in ('cx','depth','t')};receipts=[];i=0
    while i<len(p):
        if not _eligible(p[i]):
            for v in out.values():v.append(p[i])
            i+=1;continue
        j=i+1
        while j<len(p) and j-i<block_cap and _eligible(p[j]):j+=1
        block=p[i:j];options={'original':block};certificate=None
        # Avoid expensive synthesis if no exact modular phase component.
        try:
            r=intrinsic_hybrid_synthesis(n,block,state_cap=state_cap)
        except ValueError as e:
            r={'admitted':False,'reason':str(e)}
        if r['admitted']:
            options.update(r['options']);certificate={k:v for k,v in r.items() if k not in ('options','basis','physical_support')}
        for mode,rows in out.items():
            k,v=min(options.items(),key=lambda z:_key(z[1],mode));rows.extend(v)
            if k!='original':receipts.append({'start':i,'stop':j,'mode':mode,'route':k,**certificate})
        i=j
    return {f'intrinsic_affine_{m}':{'program':tuple(v),'certificates':tuple(x for x in receipts if x['mode']==m)} for m,v in out.items()}


def _window(n,ops,mode,keep,state_cap):
    objective='cx' if mode=='t' else mode
    p=compile_continuous(n,ops);suffix=tuple(r for r in ops if r[0] in CLIFFORD);axes=[Pauli(x,z,(x&z).bit_count()) for (x,z),a in p.rotations];angles=[a for _,a in p.rotations];out=[];frame=[];i=0;certs=[]
    while i<len(axes):
        j=i+1
        while j<len(axes) and j-i<256 and all(not axes[j].anticommutes(v) for v in axes[i:j]):j+=1
        chart,diag=diagonalize_commuting(n,axes[i:j],mode=objective);local=[]
        for a,p0 in zip(angles[i:j],diag):
            (x,z),sign=_canonical(p0)
            if x:raise ArithmeticError('not diagonal')
            local.append(('R',0,z,a if sign>0 else -a))
        options={'literal':tuple(local)}
        if len(local)>=3 and any(_split(row[3])[0] for row in local):
            try:r=intrinsic_hybrid_synthesis(n,local,state_cap=state_cap)
            except ValueError:r={'admitted':False}
            if r['admitted']:options.update(r['options'])
        else:r={'admitted':False}
        k,selected=min(options.items(),key=lambda kv:_key(kv[1],mode));out.extend(chart);out.extend(selected)
        if k!='literal':certs.append({'start_rotation':i,'stop_rotation':j,'route':k,**{k:v for k,v in r.items() if k not in ('options','basis','physical_support')}})
        if keep:
            frame.extend(chart)
            for k in range(j,len(axes)):axes[k]=_apply(axes[k],chart)
        else:out.extend(_undo(chart))
        i=j
    terminal=_undo(frame)+suffix;correction=reconcile_clifford(n,terminal,orders=('sparse','natural','reverse'),mode=objective)
    if signed_tableau(n,correction['gates'])!=signed_tableau(n,terminal):raise ArithmeticError('terminal correction')
    out.extend(correction['gates']);return tuple(out),certs


def intrinsic_symplectic_candidates(n,program,*,windows=(64,0),state_cap=1<<22):
    p=tuple(program);compile_continuous(n,p,fold=False)
    if not 1<=n<=64 or len(p)>4096:raise ValueError('window geometry scope')
    if not windows or any(type(w) is not int or not 0<=w<=4096 for w in windows):raise ValueError('windows')
    out={}
    for w in windows:
        width=w or max(1,len(p))
        for mode in ('cx','depth','t'):
            for keep in (False,True):
                rows=[];receipts=[]
                for i in range(0,len(p),width):
                    segment=p[i:i+width];candidate,certs=_window(n,segment,mode,keep,state_cap)
                    if _key(candidate,mode)<_key(segment,mode):rows.extend(candidate);receipts.extend(certs)
                    else:rows.extend(segment)
                out[f'intrinsic_window_{width}_{mode}_{int(keep)}']={'program':tuple(rows),'certificates':tuple(receipts)}
    return out
