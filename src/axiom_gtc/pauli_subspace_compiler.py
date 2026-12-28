"""Small Pauli-algebra blocks localized by exact symplectic Gram-Schmidt.

Only an optional reversible unitary rewrite. Anticommuting generators are
mapped to X/Z on one effective qubit, commuting radical rows to Z on
additional pivots. A whole block shares the Clifford chart and uncomputes it.
Bounded dynamic programming selects only lower gate-cost proxy blocks;
external native compilation and resource selection are separate.
"""
from functools import lru_cache
from .exact_frame_simulator import Pauli
from .exact_symmetry_gate_filter import conjugate_forward
from .continuous_heisenberg import PhaseAngle

def _independent(axes,n):
    pivots={};out=[]
    for x,z in axes:
        v=x|(z<<n)
        while v:
            k=v.bit_length()-1
            if k not in pivots:
                pivots[k]=v;out.append(Pauli(x,z,(x&z).bit_count()));break
            v^=pivots[k]
    return out

def _sign(p):
    d=(p.p-(p.x&p.z).bit_count())&3
    if d&1:raise ArithmeticError("non-Hermitian chart image")
    return -1 if d==2 else 1

def _pair_trial(P,Q,pivot,n):
    p,q=P,Q;gates=[]
    def emit(op,*w):
        nonlocal p,q
        gates.append((op,*w));p=conjugate_forward(p,op,*w);q=conjugate_forward(q,op,*w)
    support=P.x|P.z
    wires=[j for j in range(n) if support>>j&1]
    for j in wires:
        if P.x>>j&1:
            if P.z>>j&1:emit("SDG",j)
            emit("H",j)
    for j in wires:
        if j!=pivot:emit("CX",j,pivot)
    bit=1<<pivot
    if p.x or p.z!=bit or not q.x&bit:raise ArithmeticError("pair trial")
    if q.z&bit:emit("SDG",pivot)
    others=[j for j in range(n) if j!=pivot and (q.x|q.z)>>j&1]
    for j in others:
        if q.z>>j&1:
            if q.x>>j&1:emit("SDG",j)
            else:emit("H",j)
        emit("CX",pivot,j)
    if q.x!=bit or q.z:raise ArithmeticError("pair trial image")
    return tuple(gates)


def _low_cost_pair(work,n):
    # Enumerate the tiny generated Pauli span, not just displayed
    # generators: e.g. wide logical X and Y have a one-wire Z product.
    span=[]
    for mask in range(1,1<<len(work)):
        x=z=0
        for i,v in enumerate(work):
            if mask>>i&1:x^=v.x;z^=v.z
        span.append(Pauli(x,z,(x&z).bit_count()))
    span.sort(key=lambda p:((p.x|p.z).bit_count(),p.x,p.z))
    best=None
    for p in span[:min(5,len(span))]:
        anti=[q for q in span if p.anticommutes(q)]
        wires=[j for j in range(n) if (p.x|p.z)>>j&1]
        pivots=sorted({wires[0],wires[-1],wires[len(wires)//2]})
        for q in anti[:min(5,len(anti))]:
            # Also permit the first site with local anticommutation.
            candidates=sorted(set(pivots+[j for j in wires if ((p.x&q.z)^(p.z&q.x))>>j&1][:1]))
            for pivot in candidates:
                gates=_pair_trial(p,q,pivot,n)
                key=(sum(op=="CX" for op,*_ in gates),len(gates),p.x,p.z,q.x,q.z,pivot)
                if best is None or key<best[0]:best=(key,p,q,pivot,gates)
    # A radical can occupy the first few shortest span words.
    if best is None:
        p,q=next((p,q) for p in span for q in span if p.anticommutes(q))
        pivot=((p.x|p.z)&-(p.x|p.z)).bit_length()-1
        best=((),p,q,pivot,_pair_trial(p,q,pivot,n))
    return best[1:]


@lru_cache(maxsize=4096)
def localize_span(n,axes):
    if not 1<=n<=4096 or not 1<=len(axes)<=12:raise ValueError("span cap")
    work=_independent(axes,n)
    rank=len(work)
    if rank>4:raise ValueError("symplectic block rank cap")
    images=[Pauli(x,z,(x&z).bit_count()) for x,z in axes]
    chart=[];active=0;pairs=0
    def emit(op,*w):
        nonlocal work,images
        chart.append((op,*w))
        work=[conjugate_forward(a,op,*w) for a in work]
        images=[conjugate_forward(a,op,*w) for a in images]
    while work:
        options=[( (work[i].x|work[i].z|work[j].x|work[j].z).bit_count(),i,j)
                 for i in range(len(work)) for j in range(i+1,len(work)) if work[i].anticommutes(work[j])]
        if not options:
            i=min(range(len(work)),key=lambda k:(work[k].x|work[k].z).bit_count())
            seed=work[i];wires=[t for t in range(n) if (seed.x|seed.z)>>t&1]
            if (seed.x|seed.z)&active:raise ArithmeticError("commuting pivot reused")
            for t in wires:
                if seed.x>>t&1:
                    if seed.z>>t&1:emit("SDG",t)
                    emit("H",t)
            pivot=wires[len(wires)//2];bit=1<<pivot
            for t in wires:
                if t!=pivot:emit("CX",t,pivot)
            if work[i].x or work[i].z!=bit:raise ArithmeticError("commuting pivot")
            residual=[]
            for j,p in enumerate(work):
                if j==i:continue
                if p.x&bit:raise ArithmeticError("commuting residual")
                x,z=p.x,p.z&~bit
                if x or z:residual.append((x,z))
            work=_independent(residual,n);active|=bit
            continue
        P,Q,pivot,gates=_low_cost_pair(work,n)
        work=_independent([(P.x,P.z),(Q.x,Q.z)]+[(r.x,r.z) for r in work],n)
        i,j=0,1;bit=1<<pivot
        if (P.x|P.z|Q.x|Q.z)&active:raise ArithmeticError("active pivot reused")
        for op,*w in gates:emit(op,*w)
        if work[i].x or work[i].z!=bit or work[j].x!=bit or work[j].z:
            raise ArithmeticError("localized pair certificate")
        residual=[]
        for k,r in enumerate(work):
            if k in (i,j):continue
            x,z=r.x&~bit,r.z&~bit
            if x or z:residual.append((x,z))
        work=_independent(residual,n)
        active|=bit;pairs+=1
    support=0
    for v in images:support|=v.x|v.z
    if support&~active or active.bit_count()!=rank-pairs:
        raise ArithmeticError("symplectic rank certificate")
    return tuple(chart),tuple((v.x,v.z,_sign(v)) for v in images),rank,pairs,active


def _rotation_cost(x,z):
    k=(x|z).bit_count()
    if not k:return 0,0
    # CX and elementary gate-count proxy for independent parity synthesis.
    cx=2*(k-1)
    local=2*(x&~z).bit_count()+4*(x&z).bit_count()
    return cx,cx+local+1

def resource_proxy(program):
    cx,total=0,0
    for op,*w in program:
        if op=="R":
            a,b=_rotation_cost(w[0],w[1]);cx+=a;total+=b
        elif op=="CX" or op=="CNOT":cx+=1;total+=1
        elif op=="SWAP":cx+=3;total+=3
        elif op=="CZ":cx+=1;total+=1
        else:total+=1
    return cx,total

def diagonal_walk(block):
    """Shared parity walk for commuting diagonal rotations.

    All parities sharing a pivot are visited by toggling only the XOR
    difference, then the pivot is restored. Greedy pivot/path choice is
    explicitly not a minimum circuit theorem.
    """
    angles={}
    for op,x,z,a in block:
        if op!="R" or x:raise ValueError("diagonal walk requires Z axes")
        if not z:continue # global phase, only projective equivalence
        if not isinstance(a,PhaseAngle):a=PhaseAngle.radians(a)
        angles[z]=angles[z]+a if z in angles else a
    pending={k:a for k,a in angles.items() if a.r or a.p}
    out=[]
    while pending:
        pivots={i for mask in pending for i in range(mask.bit_length()) if mask>>i&1}
        pivot=max(pivots,key=lambda p:(sum(bool(mask>>p&1) for mask in pending),-p))
        group={m for m in pending if m>>pivot&1}
        cur=1<<pivot
        while group:
            nxt=min(group,key=lambda m:((cur^m).bit_count(),m))
            change=cur^nxt
            for i in range(change.bit_length()):
                if change>>i&1:out.append(("CX",i,pivot))
            out.append(("R",0,1<<pivot,pending.pop(nxt)))
            group.remove(nxt);cur=nxt
        change=cur^(1<<pivot)
        for i in range(change.bit_length()):
            if change>>i&1:out.append(("CX",i,pivot))
    return tuple(out)


def block_candidate(n,block):
    axes=tuple((w[1],w[2]) for w in block)
    chart,images,rank,pairs,active=localize_span(n,axes)
    local=[]
    for row,(x,z,sign) in zip(block,images):
        a=row[3]
        if sign<0:a=-a
        local.append(("R",x,z,a))
    inverse={"S":"SDG","SDG":"S"}
    undo=tuple((inverse.get(op,op),*w) for op,*w in reversed(chart))
    candidates=[(tuple(chart)+tuple(local)+undo,"localized")]
    if not pairs:
        candidates.append((tuple(chart)+diagonal_walk(local)+undo,"localized_parity_walk"))
    if all(row[1]==0 for row in block):
        candidates.append((diagonal_walk(block),"direct_parity_walk"))
    out,mode=min(candidates,key=lambda item:resource_proxy(item[0]))
    return tuple(out),{"rank":rank,"symplectic_pairs":pairs,"active_qubits":active.bit_count(),"chart_gates":len(chart),"mode":mode}

def compact_pauli_blocks(n,program,*,max_block=8,max_candidate_checks=4096):
    """Bounded contiguous Pauli block DP, with unchanged fallback."""
    if type(n) is not int or not 1<=n<=4096 or type(max_block) is not int or not 2<=max_block<=12 or type(max_candidate_checks) is not int or not 1<=max_candidate_checks<=100_000:
        raise ValueError("compaction bounds")
    ops=tuple(program);out=[];records=[];checks=0;i=0
    while i<len(ops):
        if ops[i][0]!="R":out.append(ops[i]);i+=1;continue
        j=i+1
        while j<len(ops) and ops[j][0]=="R":j+=1
        run=ops[i:j];dp=[None]*(len(run)+1);dp[0]=((0,0),(),())
        for end in range(1,len(run)+1):
            cx,tot=resource_proxy((run[end-1],));cost,prev,cert=dp[end-1]
            best=((cost[0]+cx,cost[1]+tot),prev+(run[end-1],),cert)
            for start in range(max(0,end-max_block),end-1):
                if checks>=max_candidate_checks:break
                checks+=1
                block=run[start:end]
                try:snippet,rec=block_candidate(n,block)
                except ValueError:continue # rank too large
                old=resource_proxy(block);new=resource_proxy(snippet)
                if new>=old:continue
                cost,prev,cert=dp[start]
                score=(cost[0]+new[0],cost[1]+new[1])
                if score<best[0]:
                    best=(score,prev+snippet,cert+({**rec,"input_rotations":end-start,
                       "old_proxy":old,"new_proxy":new},))
            dp[end]=best
        out.extend(dp[-1][1]);records.extend(dp[-1][2]);i=j
    return {"program":tuple(out),"blocks":records,"candidate_checks":checks,
            "original_proxy":resource_proxy(ops),"optimized_proxy":resource_proxy(out)}
