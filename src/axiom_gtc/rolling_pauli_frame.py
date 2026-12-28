"""Rolling local Clifford frames for Pauli rotation/readout synthesis.

Instead of uncomputing the local basis chart after every rotation, carry
the chart forward and transform subsequent Pauli labels and measurements.
Each step is an exact signed Pauli conjugation. No state-specific pruning.
The optional full-unitary route restores the accumulated frame at the end.
The chart choice is a bounded heuristic, not a global synthesis theorem.
"""
from functools import lru_cache
from .exact_frame_simulator import Pauli
from .exact_symmetry_gate_filter import conjugate_forward
from .continuous_heisenberg import PhaseAngle
from .pauli_subspace_compiler import resource_proxy

def _apply(p,gates):
    for op,*w in gates:p=conjugate_forward(p,op,*w)
    return p

def _undo(gates):
    inv={"S":"SDG","SDG":"S"}
    return tuple((inv.get(op,op),*w) for op,*w in reversed(gates))

def _canonical(p):
    d=(p.p-(p.x&p.z).bit_count())&3
    if d&1:raise ArithmeticError("non-Hermitian chart image")
    return (p.x,p.z),(-1 if d==2 else 1)

def _wires(mask):
    while mask:
        b=mask&-mask;yield b.bit_length()-1;mask^=b

@lru_cache(maxsize=16384)
def rotation_charts(x,z):
    support=list(_wires(x|z))
    if not support:return ()
    basis=[]
    for q in support:
        if x>>q&1:
            if z>>q&1:basis.append(("SDG",q))
            basis.append(("H",q))
    opts=[]
    # Enumerate feasible roots for moderate weight; cap wider instances.
    roots=support if len(support)<=12 else sorted({support[0],support[len(support)//2],support[-1]})
    for pivot in roots:
        others=[q for q in support if q!=pivot]
        star=tuple(("CX",q,pivot) for q in others)
        opts.append((pivot,tuple(basis)+star,"star"))
        remaining=others+[pivot];tree=[]
        while len(remaining)>1:
            next_layer=[]
            for i in range(0,len(remaining)-1,2):
                a,b=remaining[i:i+2];tree.append(("CX",a,b));next_layer.append(b)
            if len(remaining)%2:next_layer.append(remaining[-1])
            remaining=next_layer
        t=tuple(basis)+tuple(tree)
        if t!=tuple(basis)+star:opts.append((pivot,t,"tree"))
    return tuple(opts)

def _depth(gates):
    ready={}
    for op,*w in gates:
        d=1+max((ready.get(q,0) for q in w),default=0)
        for q in w:ready[q]=d
    return max(ready.values(),default=0)

def _axis_cost(p):
    return max(0,(p.x|p.z).bit_count()-1)

def rolling_frame(n,rotations,readouts,*,lookahead=4,mode="cx",restore_final=False,reconcile_final=False,max_checks=2_000_000,max_gate_conjugations=10_000_000):
    if type(n) is not int or not 1<=n<=4096 or type(lookahead) is not int or not 0<=lookahead<=16 or mode not in ("cx","depth"):
        raise ValueError("rolling frame configuration")
    if type(max_checks) is not int or not 1<=max_checks<=10_000_000 or type(max_gate_conjugations) is not int or not 1<=max_gate_conjugations<=100_000_000:raise ValueError("chart work cap")
    axes=[];angles=[]
    for (x,z),a in rotations:
        if any(type(q) is not int or not 0<=q<1<<n for q in (x,z)):raise ValueError("axis")
        a=a if isinstance(a,PhaseAngle) else PhaseAngle.radians(a)
        if not (x|z):continue  # projective identity
        axes.append(Pauli(x,z,(x&z).bit_count()));angles.append(a)
    if len(axes)>100_000:raise ValueError("rotation count")
    obs=[]
    for (x,z),sg in readouts:
        if any(type(q) is not int or not 0<=q<1<<n for q in (x,z)) or sg not in (-1,1):raise ValueError("readout")
        obs.append(Pauli(x,z,(x&z).bit_count()+(2 if sg<0 else 0)))
    if not obs and not (restore_final or reconcile_final):raise ValueError("missing readout")
    if restore_final and reconcile_final:raise ValueError("choose one terminal policy")
    out=[];frame=[];ledger=[];checks=0;gate_work=0
    for i,p in enumerate(axes):
        tail=axes[i+1:i+1+lookahead]
        best=None
        for pivot,gates,shape in rotation_charts(p.x,p.z):
            checks+=1+len(tail)+len(obs);gate_work+=len(gates)*(1+len(tail)+len(obs))
            if checks>max_checks or gate_work>max_gate_conjugations:return {"admitted":False,"reason":"chart work cap","checks":checks,"gate_conjugations":gate_work}
            image=_apply(p,gates)
            if image.x or image.z!=1<<pivot or image.p&1:raise ArithmeticError("rotation chart certificate")
            for keep in (True,False):
                after=[_apply(q,gates) for q in tail] if keep else tail
                rnext=[_apply(q,gates) for q in obs] if keep else obs
                cx=sum(op=="CX" for op,*_ in gates)*(1 if keep else 2)
                depth=_depth(gates)*(1 if keep else 2)
                future=sum(_axis_cost(q) for q in after)
                # Readout is a small tie-break except close to the terminal boundary.
                # A single Pauli readout costs no CX, even if it is wide.
                local=sum(q.x.bit_count()+(q.x&q.z).bit_count() for q in rnext)
                future_local=sum(q.x.bit_count() for q in after)
                restore_penalty=(sum(op=="CX" for op,*_ in gates) if keep and (restore_final or reconcile_final) else 0)
                if mode=="cx":
                    rank=(8*cx+5*future+restore_penalty,
                          4*depth+future_local,local,len(gates),not keep,pivot,shape)
                else:
                    rank=(8*depth+4*future+restore_penalty,
                          4*cx+future_local,local,len(gates),not keep,pivot,shape)
                if best is None or rank<best[0]:best=(rank,pivot,gates,shape,keep,image)
        _,pivot,gates,shape,keep,image=best
        out.extend(gates);a=angles[i] if image.p==0 else -angles[i]
        out.append(("R",0,1<<pivot,a))
        if keep:
            gate_work+=len(gates)*(len(axes)-i-1+len(obs))
            if gate_work>max_gate_conjugations:return {"admitted":False,"reason":"chart propagation cap","checks":checks,"gate_conjugations":gate_work}
            frame.extend(gates)
            for j in range(i+1,len(axes)):axes[j]=_apply(axes[j],gates)
            obs=[_apply(q,gates) for q in obs]
        else:out.extend(_undo(gates))
        ledger.append({"pivot":pivot,"shape":shape,"retained":keep,"chart_gates":len(gates)})
    if restore_final:
        gate_work+=len(frame)*len(obs)
        if gate_work>max_gate_conjugations:return {"admitted":False,"reason":"frame restoration cap","checks":checks,"gate_conjugations":gate_work}
        inverse=_undo(frame);out.extend(inverse);obs=[_apply(q,inverse) for q in obs]
    labels=tuple(_canonical(q) for q in obs)
    return {"admitted":True,"program":tuple(out),"readouts":labels,"checks":checks,
            "steps":tuple(ledger),"gate_conjugations":gate_work,"retained_frame":tuple(frame) if not restore_final else (),"final_frame_gate_count":len(frame),"proxy":resource_proxy(out)}


def rolling_full_unitary_candidates(n,primitive,*,windows=(8,16,32,128),lookahead=4):
    """Bounded full-unitary windows: restore rolling chart then materialize
    original Clifford product. Return separate CX/depth candidates.
    """
    from .continuous_heisenberg import compile_continuous
    if not windows or any(type(w) is not int or not 1<=w<=4096 for w in windows):raise ValueError("window cap")
    ops=tuple(primitive)
    if any(not row or row[0] not in ("R","H","S","SDG","X","Y","Z","CX","CNOT","CZ","SWAP") for row in ops):raise ValueError("expected R/Clifford primitives")
    compile_continuous(n,ops,fold=False)
    out={}
    for width in dict.fromkeys(windows):
        for mode in ("cx","depth"):
            result=[];kept=0
            for i in range(0,len(ops),width):
                segment=ops[i:i+width];p=compile_continuous(n,segment)
                chart=rolling_frame(n,p.rotations,(),lookahead=lookahead,mode=mode,restore_final=True)
                if not chart["admitted"]:
                    result.extend(segment);continue
                suffix=tuple(row for row in segment if row[0]!="R")
                # This API takes primitive rows: R or supported Clifford only.
                if any(row[0] in ("RX","RY","RZ","T","TDG") for row in suffix):raise ValueError("expected R/Clifford primitives")
                candidate=chart["program"]+suffix
                a,b=resource_proxy(segment),resource_proxy(candidate)
                # Retain exact original segment if no gate-count proxy win.
                if b<a:result.extend(candidate);kept+=1
                else:result.extend(segment)
            out[f"rolling_full_{width}_{mode}"]={"program":tuple(result),"proxy":resource_proxy(result),"transported_windows":kept}
    return out
