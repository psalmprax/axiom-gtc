"""Exact Clifford closure of Pauli phase rotations.

A rational-pi quarter turn is a Clifford, and a half turn is a tensor
Pauli. Continuous-angle rotations are NOT rounded into this class. Fold
identical commuting axes across their entire bounded anticommutation
barrier, promote resulting Clifford rotations, and iterate the transported
frame. This can discover cancellations inaccessible to literal windows.
"""
from .continuous_heisenberg import PhaseAngle as A,compile_continuous
from .exact_frame_simulator import Pauli
from .rolling_pauli_frame import rotation_charts,_apply,_undo
from .clifford_reconciliation import CLIFFORD,reconcile_clifford,signed_tableau
from .reconciled_full_unitary import reconciled_window,_proxy
from .commuting_geometry import _grouped_window


def _clifford_rotation(x,z,a):
    if not isinstance(a,A):a=A.radians(a)
    if a.r or (2*a.p).denominator!=1:return None
    k=int(2*a.p)%4
    if not (x|z) or not k:return ()
    if k==2:
        return tuple(('Y' if x>>i&1 and z>>i&1 else 'X' if x>>i&1 else 'Z',i) for i in range((x|z).bit_length()) if (x|z)>>i&1)
    p=Pauli(x,z,(x&z).bit_count());pivot,chart,_=min(rotation_charts(x,z),key=lambda q:(_proxy(q[1],'cx'),q[0]))
    v=_apply(p,chart)
    if v.x or v.z!=1<<pivot or v.p&1:raise ArithmeticError('Clifford angle chart')
    q=k if v.p==0 else (-k)%4
    return chart+((('S' if q==1 else 'SDG'),pivot),)+_undo(chart)


def _fold_all(rotations,check_cap=2_000_000):
    """Merge across a complete commuting backward barrier, not 32 positions."""
    out=[];checks=merges=0
    for p,a in rotations:
        merged=False
        for j in range(len(out)-1,-1,-1):
            b,t=out[j];checks+=1
            if checks>check_cap:return tuple(rotations),0,checks,False
            if b==p:
                c=a+t;del out[j]
                if c!=A():out.insert(j,(p,c))
                merges+=1;merged=True;break
            if ((b[0]&p[1]).bit_count()+(b[1]&p[0]).bit_count())&1:break
        if not merged:out.append((p,a))
    return tuple(out),merges,checks,True


def close_window(n,ops,*,rounds=8):
    if type(rounds) is not int or not 1<=rounds<=16:raise ValueError('closure rounds')
    src=tuple(ops);compile_continuous(n,src,fold=False);promoted=folded=checks=0
    for _ in range(rounds):
        # Clifford gates are transported in the exact signed frame. The
        # physically ordered Clifford subsequence is the terminal product.
        p=compile_continuous(n,src,fold=False);suffix=tuple(r for r in src if r[0] in CLIFFORD)
        rs,count,work,ok=_fold_all(p.rotations);folded+=count;checks+=work
        out=[];conversions=0
        for (x,z),a in rs:
            g=_clifford_rotation(x,z,a)
            if g is None:out.append(('R',x,z,a))
            else:out.extend(g);conversions+=1
        promoted+=conversions;src=tuple(out)+suffix
        if not conversions:break
    return {'program':src,'promoted':promoted,'folded':folded,'checks':checks}


def closure_candidates(n,program,*,windows=(16,64,0)):
    program=tuple(program);compile_continuous(n,program,fold=False)
    if type(n) is not int or not 1<=n<=64 or len(program)>4096:raise ValueError('closure scope')
    if not windows or any(type(w) is not int or not 0<=w<=4096 for w in windows):raise ValueError('windows')
    out={}
    for w in windows:
        width=w or max(1,len(program))
        for mode in ('cx','depth'):
            rows=[];receipts=[]
            for i in range(0,len(program),width):
                block=program[i:i+width];r=close_window(n,block);c=r['program']
                # Avoid invoking expensive synthesis if nothing folded/promoted.
                if not (r['promoted'] or r['folded']):rows.extend(block);continue
                best=min((block,c,reconciled_window(n,c,mode=mode)['program']),key=lambda x:_proxy(x,mode));rows.extend(best)
                if best!=block:receipts.append({k:v for k,v in r.items() if k!='program'})
            out[f'closure_{width}_{mode}']={'program':tuple(rows),'receipts':tuple(receipts)}
    return out
