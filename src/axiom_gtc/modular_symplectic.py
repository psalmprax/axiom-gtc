"""Full-unitary modular phase geometry in transported signed Pauli frames.

Unlike purely diagonal block optimization, this route first transports all
Cliffords inside a window, partitions the remaining ordered Pauli rotations
into commuting subspaces, diagonalizes each subspace and reduces its phase
polynomial modulo 8, then restores one exact terminal Clifford chart.
"""
from .continuous_heisenberg import compile_continuous,PhaseAngle
from .rolling_pauli_frame import _apply,_undo,_canonical
from .exact_frame_simulator import Pauli
from .clifford_reconciliation import CLIFFORD,reconcile_clifford,signed_tableau
from .commuting_geometry import diagonalize_commuting
from .affine_phase_network import synthesize_affine_phase
from .modular_phase_geometry import modular_phase_options,_split
from .reconciled_full_unitary import _proxy


def _t_proxy(p):
    # Count exact odd pi/4 gadgets, not arbitrary rotation synthesis T cost.
    raw=0;other=0
    for r in p:
        if r[0]!='R':continue
        a=r[3] if isinstance(r[3],PhaseAngle) else PhaseAngle.radians(r[3]);k,res=_split(a)
        if res!=PhaseAngle():other+=1
        elif k&1:raw+=1
    return other,raw


def _key(p,mode):return (_t_proxy(p),_proxy(p,'cx')) if mode=='t' else _proxy(p,mode)


def _window(n,ops,mode,keep):
    objective='cx' if mode=='t' else mode
    p=compile_continuous(n,ops);suffix=tuple(r for r in ops if r[0] in CLIFFORD);axes=[Pauli(x,z,(x&z).bit_count()) for (x,z),a in p.rotations];angles=[a for _,a in p.rotations]
    out=[];frame=[];i=0;certs=[]
    while i<len(axes):
        j=i+1
        while j<len(axes) and j-i<64 and all(not axes[j].anticommutes(v) for v in axes[i:j]):j+=1
        chart,diag=diagonalize_commuting(n,axes[i:j],mode=objective);local=[]
        for a,p0 in zip(angles[i:j],diag):
            (x,z),sign=_canonical(p0)
            if x:raise ArithmeticError('not diagonal')
            local.append(('R',0,z,a if sign>0 else -a))
        # Avoid costly search on blocks with no pi/4 coefficients or single gadget.
        opts={k:{'program':v} for k,v in synthesize_affine_phase(n,local,exact_cap=0)['options'].items()}
        if len(local)>=3 and any(_split(row[3])[0] for row in local):opts.update(modular_phase_options(n,local,move_cap=20000))
        r=min(opts,key=lambda k:_key(opts[k]['program'],mode));selected=opts[r];out.extend(chart);out.extend(selected['program'])
        if 'certificate' in selected:certs.append({'start_rotation':i,'stop_rotation':j,'route':r,**selected['certificate']})
        if keep:
            frame.extend(chart)
            for k in range(j,len(axes)):axes[k]=_apply(axes[k],chart)
        else:out.extend(_undo(chart))
        i=j
    terminal=_undo(frame)+suffix;correction=reconcile_clifford(n,terminal,orders=('sparse','natural','reverse'),mode=objective)
    if signed_tableau(n,correction['gates'])!=signed_tableau(n,terminal):raise ArithmeticError('terminal correction')
    out.extend(correction['gates']);return tuple(out),certs


def modular_symplectic_candidates(n,program,*,windows=(24,64,0)):
    program=tuple(program);compile_continuous(n,program,fold=False)
    if not 1<=n<=24 or len(program)>4096:raise ValueError('geometry cap')
    if not windows or any(type(w) is not int or not 0<=w<=4096 for w in windows):raise ValueError('window')
    out={}
    for w in windows:
        width=w or max(1,len(program))
        for mode in ('cx','depth','t'):
            for keep in (False,True):
                rows=[];receipts=[]
                for i in range(0,len(program),width):
                    segment=program[i:i+width];candidate,certs=_window(n,segment,mode,keep)
                    if _key(candidate,mode)<_key(segment,mode):rows.extend(candidate);receipts.extend(certs)
                    else:rows.extend(segment)
                out[f'modular_geometry_{width}_{mode}_{int(keep)}']={'program':tuple(rows),'modular_receipts':tuple(receipts)}
    return out
