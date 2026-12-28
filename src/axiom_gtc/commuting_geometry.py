"""Multi-axis commuting geometry with retained signed Clifford chart.

Transport all rotations in a bounded window into a common Clifford frame.
A maximal commuting run is diagonalized by constructive symplectic
elimination. The remaining axes are transported through that chart, and
only the terminal net Clifford is restored. The phase network operates on
the entire diagonal subspace instead of isolated Pauli gadgets.
"""
from .continuous_heisenberg import compile_continuous,PhaseAngle
from .rolling_pauli_frame import _apply,_undo,_canonical,rotation_charts
from .exact_frame_simulator import Pauli
from .clifford_reconciliation import CLIFFORD,reconcile_clifford,signed_tableau
from .affine_phase_network import synthesize_affine_phase
from .reconciled_full_unitary import _proxy
from .pauli_subspace_compiler import resource_proxy


def diagonalize_commuting(n,axes,*,mode='cx'):
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    axes=tuple(axes)
    if any(not isinstance(p,Pauli) or p.x>=1<<n or p.z>=1<<n or not p.hermitian() for p in axes):raise ValueError('axes')
    if any(p.anticommutes(q) for i,p in enumerate(axes) for q in axes[:i]):raise ValueError('noncommuting')
    images=list(axes);chart=[];locked=0
    while any(p.x for p in images):
        # Previous pivots are Z-only and may be left in other rows. Reduce
        # an offending generator only on unused coordinates.
        best=None
        # All candidate rows are legitimate commuting generators; cap tests.
        seeds=sorted({(p.x,p.z&~locked) for p in images if p.x},key=lambda p:((p[0]|p[1]).bit_count(),p))[:8]
        for x,z in seeds:
            for pivot,gates,shape in rotation_charts(x,z):
                mapped=[_apply(p,gates) for p in images]
                new_weight=sum((p.x|p.z).bit_count() for p in mapped)
                rank=(_proxy(gates,mode)[0],sum(p.x.bit_count() for p in mapped),new_weight,len(gates),pivot,shape)
                if best is None or rank<best[0]:best=(rank,pivot,gates,mapped)
        _,pivot,gates,images=best;chart.extend(gates);locked|=1<<pivot
        if any(p.x&locked for p in images):raise ArithmeticError('diagonalization invariant')
    if any(_apply(p,chart)!=a for p,a in zip(axes,images)):raise ArithmeticError('chart verification')
    return tuple(chart),tuple(images)


def _grouped_window(n,ops,mode,keep):
    p=compile_continuous(n,ops);suffix=tuple(r for r in ops if r[0] in CLIFFORD)
    axes=[Pauli(x,z,(x&z).bit_count()) for (x,z),a in p.rotations];angles=[a for _,a in p.rotations]
    out=[];frame=[];i=0;groups=0;max_group=0;phase_certs=0
    # Preserve transported rotation order. Use maximal commuting prefixes of
    # the current sequence; no noncommuting rotation swaps.
    while i<len(axes):
        j=i+1
        while j<len(axes) and j-i<32 and all(not axes[j].anticommutes(v) for v in axes[i:j]):j+=1
        group=axes[i:j];chart,diag=diagonalize_commuting(n,group,mode=mode)
        local=[]
        for a,p0 in zip(angles[i:j],diag):
            (x,z),sign=_canonical(p0)
            if x:raise ArithmeticError('nondiagonal')
            local.append(('R',0,z,a if sign>0 else -a))
        # Direct literal diagonal phase expression remains fallback.
        plan=synthesize_affine_phase(n,local,exact_cap=0)
        selected=min(plan['options'].values(),key=lambda v:_proxy(v,mode))
        out.extend(chart);out.extend(selected)
        if keep:
            frame.extend(chart)
            for k in range(j,len(axes)):axes[k]=_apply(axes[k],chart)
        else:out.extend(_undo(chart))
        groups+=1;max_group=max(max_group,j-i);phase_certs+=len(plan['options'])-1;i=j
    terminal=_undo(frame)+suffix
    correction=reconcile_clifford(n,terminal,orders=('sparse','natural','reverse'),mode=mode)
    if signed_tableau(n,correction['gates'])!=signed_tableau(n,terminal):raise ArithmeticError('terminal correction')
    out.extend(correction['gates'])
    return tuple(out),{'commuting_groups':groups,'largest_group':max_group,'phase_certificates':phase_certs,'verified_terminal_generators':2*n}


def commuting_geometry_candidates(n,program,*,windows=(24,64,0)):
    program=tuple(program);compile_continuous(n,program,fold=False)
    if n>24 or len(program)>4096:raise ValueError('geometry search bound')
    if not windows or any(type(w) is not int or not 0<=w<=4096 for w in windows):raise ValueError('window')
    out={}
    for w in windows:
        width=w or max(1,len(program))
        for mode in ('cx','depth'):
            for keep in (False,True):
                rows=[];receipts=[]
                for i in range(0,len(program),width):
                    segment=program[i:i+width];candidate,receipt=_grouped_window(n,segment,mode,keep)
                    if _proxy(candidate,mode)<_proxy(segment,mode):rows.extend(candidate);receipts.append(receipt)
                    else:rows.extend(segment)
                out[f'geometry_{width}_{mode}_{int(keep)}']={'program':tuple(rows),'windows':tuple(receipts),'proxy':resource_proxy(rows)}
    return out
