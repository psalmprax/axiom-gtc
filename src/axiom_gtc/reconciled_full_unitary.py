"""Reconcile terminal Clifford frames, preserving the complete unitary.

Every window transports its Pauli rotations, carries forward a signed
Clifford chart, and combines the inverse retained chart with the original
final Clifford product before synthesizing. All correction candidates must
pass exact signed-generator equality. Original segments remain a fallback.
"""
from .continuous_heisenberg import compile_continuous
from .rolling_pauli_frame import rolling_frame,_undo,_depth
from .clifford_reconciliation import reconcile_clifford,signed_tableau,CLIFFORD,_cx_cost
from .pauli_subspace_compiler import resource_proxy

def _proxy(rows,mode):
    cx,total=resource_proxy(rows)
    expanded=[]
    for op,*w in rows:
        if op=="R":
            x,z,a=w;support=[q for q in range((x|z).bit_length()) if (x|z)>>q&1]
            if not support:continue
            pivot=support[-1];basis=[]
            for q in support:
                if x>>q&1:
                    if z>>q&1:basis.append(("SDG",q))
                    basis.append(("H",q))
            chart=tuple(basis)+tuple(("CX",q,pivot) for q in support[:-1])
            expanded.extend(chart);expanded.append(("RZ",pivot));expanded.extend(_undo(chart))
        elif op=="SWAP":expanded.extend((("CX",w[0],w[1]),("CX",w[1],w[0]),("CX",w[0],w[1])))
        else:expanded.append((op,*w))
    approx_depth=_depth(expanded)
    return (cx,total,approx_depth) if mode=="cx" else (approx_depth,cx,total)

def reconciled_window(n,segment,*,mode="cx",lookahead=4,external_synth=None):
    segment=tuple(segment)
    if any(not r or r[0] not in CLIFFORD|{"R"} for r in segment):raise ValueError("R/Clifford primitives")
    p=compile_continuous(n,segment)
    # Keep the complete original Clifford product, including signs.
    suffix=tuple(r for r in segment if r[0] in CLIFFORD)
    if p.rotations:
        plan=rolling_frame(n,p.rotations,(),lookahead=lookahead,mode=mode,reconcile_final=True)
        if not plan["admitted"]:return {"program":segment,"mode":"fallback","verified_generators":0,"literal_cx":0,"reconciled_cx":0}
        rolling=plan["program"];frame=plan["retained_frame"]
    else:rolling=frame=()
    terminal=_undo(frame)+suffix
    cert=reconcile_clifford(n,terminal,orders=("sparse","natural"),mode=mode)
    options=dict(cert["options"])
    if external_synth and len(terminal)>1:
        target=signed_tableau(n,terminal)
        for key,rows in external_synth(n,terminal).items():
            rows=tuple(rows)
            if signed_tableau(n,rows)!=target:raise ArithmeticError("external signed correction mismatch")
            options["external_"+key]=rows
    name,best=min(options.items(),key=lambda item:_proxy(rolling+item[1],mode))
    trial=rolling+best
    if signed_tableau(n,best)!=signed_tableau(n,terminal):raise ArithmeticError("terminal certificate")
    return {"program":trial,"mode":name,"verified_generators":2*n,
            "literal_cx":_cx_cost(terminal),"reconciled_cx":_cx_cost(best),"proxy":resource_proxy(trial),"frame_gates":len(frame)}

def reconciled_full_unitary_candidates(n,primitive,*,windows=(8,16,32,64,128,0),external_synth=None):
    ops=tuple(primitive);compile_continuous(n,ops,fold=False)
    if not windows or any(type(w) is not int or not 0<=w<=4096 for w in windows):raise ValueError("window cap")
    out={}
    cache={}
    for width in dict.fromkeys(windows):
        width=width or max(1,len(ops))
        for mode in ("cx","depth"):
            result=[];records=[]
            for i in range(0,len(ops),width):
                segment=ops[i:i+width];key=(segment,mode)
                if key not in cache:cache[key]=reconciled_window(n,segment,mode=mode,external_synth=external_synth)
                a=cache[key]
                if _proxy(a["program"],mode)<_proxy(segment,mode):
                    result.extend(a["program"]);records.append({k:v for k,v in a.items() if k!="program"})
                else:result.extend(segment)
            out[f"reconciled_{width}_{mode}"]={"program":tuple(result),"proxy":resource_proxy(result),"selected_windows":tuple(records)}
    return out
