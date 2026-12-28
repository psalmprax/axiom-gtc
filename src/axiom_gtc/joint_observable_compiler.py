"""Exact observable-specific multi-readout circuit selection (experimental).

All outputs are Pauli operator pullback identities, not full-state
equivalence. Joint readout is supported only for commuting observables.
No device-specific noise or QEC claim.
"""
from dataclasses import dataclass
from .continuous_heisenberg import ContinuousProgram,PhaseAngle
from .exact_frame_simulator import Pauli
from .exact_symmetry_gate_filter import conjugate_forward

def _word(p,n):return p[0]|(p[1]<<n)
def _pair(v,n):return v&((1<<n)-1),v>>n
def symplectic(a,b):return ((a[0]&b[1]).bit_count()+(a[1]&b[0]).bit_count())&1

def _insert(rows,p,n):
    v=_word(p,n)
    while v:
        k=v.bit_length()-1
        if k not in rows:
            rows[k]=v
            return
        v^=rows[k]

def _check_obs(n,obs):
    obs=tuple(tuple(p) for p in obs)
    if not 1<=len(obs)<=256 or any(len(p)!=2 or any(type(x) is not int or not 0<=x<1<<n for x in p) for p in obs):
        raise ValueError("observable domain")
    return obs

def joint_observable_slice(program,observables,*,max_checks=2_000_000):
    if not isinstance(program,ContinuousProgram):
        raise ValueError("continuous program required")
    obs=_check_obs(program.n,observables)
    if type(max_checks) is not int or not 1<=max_checks<=10_000_000:raise ValueError("cone budget")
    labels=tuple(program.observable(x,z) for x,z in obs)
    rows={};n=program.n
    for p,s in labels:_insert(rows,p,n)
    keep=[];checks=0
    for p,a in reversed(program.rotations):
        active=False
        for v in rows.values():
            checks+=1
            if checks>max_checks:
                return {"rotations":program.rotations,"readouts":labels,"skipped":0,
                        "checks":checks,"budget_fallback":True}
            if symplectic(p,_pair(v,n)):
                active=True;break
        if active:
            keep.append((p,a));_insert(rows,p,n)
    keep=tuple(reversed(keep))
    return {"rotations":keep,"readouts":labels,"skipped":len(program.rotations)-len(keep),
            "checks":checks,"budget_fallback":False}


def _canonical(p):
    d=(p.p-(p.x&p.z).bit_count())&3
    if d&1:raise ArithmeticError("non-Hermitian")
    return (p.x,p.z),-1 if d==2 else 1

_ARITY={"H":1,"S":1,"SDG":1,"X":1,"Y":1,"Z":1,"CX":2,"CNOT":2,"CZ":2,"SWAP":2}

def primitive_operator_cone(n,primitive,obs,*,max_checks=2_000_000):
    """Stronger conventional baseline: local Pauli span backward cone.

    Unlike global Clifford-frame slicing, preserves retained original
    Clifford gates and original readout labels. This can win on depth.
    The primitive language here consists of R plus supported Cliffords.
    """
    if type(n) is not int or not 1<=n<=4096:raise ValueError("width")
    if type(max_checks) is not int or not 1<=max_checks<=10_000_000:raise ValueError("cone budget")
    obs=_check_obs(n,obs);rows={}
    for p in obs:_insert(rows,p,n)
    program=tuple(primitive);out=[];work=0
    if len(program)>100_000:raise ValueError("program bound")
    # Validate even instructions which will be removed or bypassed by a budget fallback.
    for row in program:
        if not isinstance(row,(tuple,list)) or not row:raise ValueError("instruction row")
        op,*w=row
        if op=="R":
            if len(w)!=3 or any(type(v) is not int or not 0<=v<1<<n for v in w[:2]):raise ValueError("rotation")
            if not isinstance(w[2],PhaseAngle):PhaseAngle.radians(w[2])
        elif op in _ARITY:
            if len(w)!=_ARITY[op] or any(type(q) is not int or not 0<=q<n for q in w) or len(set(w))!=len(w):
                raise ValueError("Clifford")
        else:raise ValueError("primitive cone requires R and Clifford rows")
    for op,*w in reversed(program):
        if op=="R":
            if len(w)!=3 or any(type(v) is not int or not 0<=v<1<<n for v in w[:2]):raise ValueError("rotation")
            p=tuple(w[:2]);active=False
            for v in rows.values():
                work+=1
                if work>max_checks:return {"program":program,"checks":work,"budget_fallback":True}
                if symplectic(p,_pair(v,n)):
                    active=True;break
            if active:
                out.append((op,*w));_insert(rows,p,n)
        elif op in _ARITY:
            if len(w)!=_ARITY[op] or any(type(q) is not int or not 0<=q<n for q in w) or len(set(w))!=len(w):
                raise ValueError("Clifford")
            changed=False;new={}
            for v in rows.values():
                work+=1
                if work>max_checks:return {"program":program,"checks":work,"budget_fallback":True}
                a,b=_pair(v,n)
                src=Pauli(a,b,(a&b).bit_count())
                dst=conjugate_forward(src,{"S":"SDG","SDG":"S"}.get(op,op),*w)
                if dst!=src:changed=True
                _insert(new,(dst.x,dst.z),n)
            if changed:out.append((op,*w));rows=new
        else:raise ValueError("primitive cone requires R and Clifford rows")
    return {"program":tuple(reversed(out)),"checks":work,"budget_fallback":False}


def qwc(a,b):
    # Difference between nonidentity local Paulis.
    return not bool((a[0]|a[1])&(b[0]|b[1])&((a[0]^b[0])|(a[1]^b[1])))

def group_observables(observables,*,commuting=False):
    """Deterministic greedy graph coloring. Output input-index groups."""
    obs=tuple(tuple(p) for p in observables)
    if len(obs)>256 or any(len(p)!=2 or any(type(x) is not int or x<0 for x in p) for p in obs):
        raise ValueError("observable masks")
    relation=(lambda a,b:not symplectic(a,b)) if commuting else qwc
    order=sorted(range(len(obs)),key=lambda i:(-sum(not relation(obs[i],q) for q in obs),i))
    groups=[]
    for i in order:
        for group in groups:
            if all(relation(obs[i],obs[j]) for j in group):
                group.append(i);break
        else:groups.append([i])
    return tuple(tuple(sorted(g)) for g in groups)


@dataclass(frozen=True)
class ReadoutChart:
    gates:tuple
    z_masks:tuple
    signs:tuple
    local_only:bool


def commuting_readout(n,readouts,*,max_gates=100_000):
    """Joint Clifford measurement chart for any commuting Hermitian Paulis.

    Returns explicit basis-change gates mapping each original Pauli to a
    signed Z-only parity, including dependent and signed generators.
    The measurement outcomes can be reused for all parities.
    """
    if type(n) is not int or not 1<=n<=4096 or type(max_gates) is not int or not 1<=max_gates<=1_000_000:
        raise ValueError("readout width or gate cap")
    obs=tuple(readouts)
    labels=_check_obs(n,[p for p,s in obs])
    if any(s not in (-1,1) for p,s in obs):raise ValueError("readout sign")
    if any(symplectic(a,b) for i,a in enumerate(labels) for b in labels[i+1:]):
        raise ValueError("noncommuting observables")
    originals=[Pauli(x,z,(x&z).bit_count()+(2 if sign<0 else 0)) for (x,z),sign in obs]
    work=list(originals);gates=[]
    def emit(op,*w):
        nonlocal work,originals
        if len(gates)>=max_gates:raise ValueError("readout gate cap")
        gates.append((op,*w))
        work=[conjugate_forward(v,op,*w) for v in work]
        originals=[conjugate_forward(v,op,*w) for v in originals]
    local=all(qwc(a,b) for i,a in enumerate(labels) for b in labels[i+1:])
    if local:
        xx=zz=0
        for a,b in labels:xx|=a;zz|=b
        for q in range(n):
            if xx>>q&1:
                if zz>>q&1:emit("SDG",q)
                emit("H",q)
    else:
        pivots=0
        while any(v.x|v.z for v in work):
            i=min((i for i,v in enumerate(work) if v.x|v.z),
                  key=lambda j:((work[j].x|work[j].z).bit_count(),work[j].x,work[j].z,j))
            seed=work[i];support=seed.x|seed.z
            if support&pivots:raise ArithmeticError("readout elimination invariant")
            wires=[q for q in range(n) if support>>q&1]
            for q in wires:
                if seed.x>>q&1:
                    if seed.z>>q&1:emit("SDG",q)
                    emit("H",q)
            pivot=wires[len(wires)//2]
            for q in wires:
                if q!=pivot:emit("CX",q,pivot)
            seed=work[i]
            if seed.x or seed.z!=1<<pivot:raise ArithmeticError("readout pivot invariant")
            new=[]
            for j,v in enumerate(work):
                if j==i:continue
                if v.x>>pivot&1:raise ArithmeticError("commuting pivot")
                if v.z>>pivot&1:v=v@seed
                if v.x or v.z:new.append(v)
            work=new;pivots|=1<<pivot
    if any(v.x or v.p&1 for v in originals):raise ArithmeticError("readout not diagonal")
    return ReadoutChart(tuple(gates),tuple(v.z for v in originals),
                        tuple(-1 if v.p&2 else 1 for v in originals),local)


def plan_score(counts,objective="cx"):
    """Return external resource ranking, preserving a depth-aware alternative."""
    if objective=="cx":
        return counts["cx"],counts["total_gates"],counts["max_depth"],counts["settings"]
    if objective=="depth":
        return counts["max_depth"],counts["cx"],counts["total_gates"],counts["settings"]
    if objective=="settings":
        return counts["settings"],counts["cx"],counts["max_depth"],counts["total_gates"]
    if objective=="duration":
        return counts["depth_sum"],counts["settings"],counts["cx"],counts["total_gates"]
    raise ValueError("objective")

def select_resource_plan(conventional,candidates,*,objective="cx",matched_settings=True,strict_pareto=False):
    """Select an opt-in route subject to explicit resource constraints.

    Counts must use identical requested readouts and the same gate basis.
    Strict Pareto refuses increases in CX, total gates, max depth, summed
    depth or measurement settings. The conventional plan is a valid fallback.
    """
    required=("cx","total_gates","max_depth","depth_sum","settings")
    if any(type(conventional.get(k)) is not int or conventional[k]<0 for k in required):
        raise ValueError("invalid conventional resource counts")
    options=[conventional]
    for p in candidates:
        if any(type(p.get(k)) is not int or p[k]<0 for k in required):
            raise ValueError("invalid resource counts")
        if matched_settings and p["settings"]>conventional["settings"]:continue
        if strict_pareto and any(p[k]>conventional[k] for k in required):continue
        options.append(p)
    return min(options,key=lambda p:plan_score(p,objective))
