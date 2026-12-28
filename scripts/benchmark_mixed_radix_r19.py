"""Reproduce the R19 mixed-radix compiler panel and export qubit circuits."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time
import statistics
import numpy as np
from axiom_gtc.mixed_radix_circuit import MixedRadixCompiler,Operation,metrics,packed_circuit
from axiom_gtc.sparse_quantum import SparseQuantum

def workload(c,n,kind,seed):
    rng=random.Random(seed)
    ops=[]
    if kind=="segmented":
        for segment in ("binary","phase","binary"):
            for _ in range(n):
                ops.append(Operation("add",rng.randrange(c.a+1),rng.randrange(c.controls)))
                if segment=="binary":
                    ops.append(Operation("binary_phase",c.a+rng.randrange(c.w)))
                else:
                    ops.append(Operation("residue",rng.randrange(c.q)))
        return tuple(ops)
    for i in range(n):
        ops.append(Operation("add",rng.randrange(c.a+1),rng.randrange(c.controls)))
        if kind in ("phase","mixed"):
            ops.append(Operation("residue",rng.randrange(c.q)))
            if i%3==0:
                ops.append(Operation("low_phase",rng.randrange(c.a),rng.randrange(c.q)))
        if kind=="mixed" and i%2==0:
            ops.append(Operation("binary_phase",c.a+rng.randrange(c.w)))
    return tuple(ops)

def expected_vector(c,ops,inputs):
    # Independent reference, direct N-modular arithmetic and phase predicates.
    x=inputs & ((1<<c.n)-1)
    ctrl=inputs>>c.n
    sign=np.ones(inputs.shape,dtype=np.int8)
    for o in ops:
        if o.kind=="add":
            active=((ctrl>>o.control)&1).astype(bool)
            delta=np.uint64(1<<o.index)
            valid=x<c.modulus
            v=(x+delta)%c.modulus
            padding=(x&np.uint64(~((1<<c.a)-1)&((1<<c.n)-1)))|((x+delta)&((1<<c.a)-1))
            x=np.where(active,np.where(valid,v,padding),x)
        elif o.kind=="binary_phase":
            sign*=1-2*((x>>o.index)&1).astype(np.int8)
        else:
            r=o.index if o.kind=="residue" else o.control
            active=(x<c.modulus)&(x%c.q==r)
            if o.kind=="low_phase":
                active&=((x>>o.index)&1).astype(bool)
            sign[active]*=-1
    return (ctrl<<c.n)|x,sign

def gate_vector(gates,inputs):
    state=inputs.copy()
    sign=np.ones(inputs.shape,dtype=np.int8)
    for g in gates:
        phase=g.kind in ("Z","CZ","CCZ")
        cs=g.wires if phase else g.wires[:-1]
        on=np.uint64(sum(1<<wire for wire in cs))
        active=(state&on)==on
        if phase:
            sign[active]*=-1
        else:
            state[active]^=np.uint64(1<<g.wires[-1])
    return state,sign

def gate_scalar(gates, x):
    s=1
    for g in gates:
        phase=g.kind in ("Z","CZ","CCZ")
        mask=sum(1<<w for w in (g.wires if phase else g.wires[:-1]))
        if x&mask==mask:
            if phase:
                s=-s
            else:
                x^=1<<g.wires[-1]
    return x,s

def expected_scalar(c,ops,value):
    controls,x=divmod(value,1<<c.n)
    phase=1
    for o in ops:
        if o.kind=="add":
            if controls>>o.control&1:
                if x<c.modulus:
                    x=(x+2**o.index)%c.modulus
                else:
                    hi,lo=divmod(x,2**c.a)
                    x=(hi<<c.a)|((lo+2**o.index)%(2**c.a))
        elif o.kind=="binary_phase":
            phase*=(-1)**((x>>o.index)&1)
        elif o.kind=="residue":
            if x<c.modulus and x%c.q==o.index:
                phase=-phase
        elif x<c.modulus and x%c.q==o.control and (x>>o.index)&1:
            phase=-phase
    return (controls<<c.n)|x,phase

def standard_gates(gates,base):
    # Pack scratch wires; emit CCZ as H/CCX/H, no nonstandard gates.
    used=sorted({w for g in gates for w in g.wires if w>=base})
    pack={w:w for w in range(base)}
    pack.update({w:base+i for i,w in enumerate(used)})
    standard=[]
    for g in gates:
        ws=tuple(pack[w] for w in g.wires)
        if g.kind=="CCZ":
            standard.extend((("h",(ws[-1],)),("ccx",ws),("h",(ws[-1],))))
        else:
            standard.append((g.kind.lower(),ws))
    return base+len(used),standard

def export_qasm(gates,base,path):
    width,standard=standard_gates(gates,base)
    s='OPENQASM 2.0;\ninclude "qelib1.inc";\n'+f'qreg q[{width}];\n'
    s+=''.join(k+' '+','.join(f'q[{w}]' for w in ws)+';\n' for k,ws in standard)
    path.write_text(s)
    return {"file":path.name,"sha256":hashlib.sha256(s.encode()).hexdigest(),
            "width":width,"instructions":len(standard)}

def statevector_test(c,ops):
    # Independently apply the standard QASM gate set including H, not an
    # amplitude-table lookup. Arbitrary complex amplitudes on all basis inputs.
    rng=np.random.default_rng(20261228)
    gs0=c.compile(ops,"binary")
    gs1=c.compile(ops,"adaptive")
    err=0.0
    leakage=0.0
    for trial in range(3):
        v=rng.normal(size=1<<c.base)+1j*rng.normal(size=1<<c.base)
        v/=np.linalg.norm(v)
        expected=np.zeros_like(v)
        for x in range(len(v)):
            y,s=expected_scalar(c,ops,x)
            expected[y]=v[x]*s
        for seq in (gs0,gs1):
            width,std=standard_gates(seq,c.base)
            state=np.zeros(1<<width,dtype=np.complex128)
            state[:len(v)]=v
            idx=np.arange(len(state),dtype=np.int64)
            for name,ws in std:
                t=ws[-1]
                bit=1<<t
                if name=="h":
                    l=idx[(idx&bit)==0];r=l|bit
                    a,b=state[l].copy(),state[r].copy()
                    state[l]=(a+b)/np.sqrt(2);state[r]=(a-b)/np.sqrt(2)
                elif name in ("z","cz"):
                    mask=sum(1<<w for w in ws)
                    state[idx&mask==mask]*=-1
                else:
                    mask=sum(1<<w for w in ws[:-1])
                    l=idx[((idx&mask)==mask)&((idx&bit)==0)];r=l|bit
                    state[l],state[r]=state[r].copy(),state[l].copy()
            e=float(np.max(np.abs(state[:len(v)]-expected)))
            l=float(np.linalg.norm(state[len(v):]))
            err=max(err,e)
            leakage=max(leakage,l)
            assert e<1e-12 and l<1e-12
    return {"complex_superpositions":3,"circuits_compared":2,
            "max_amplitude_error":err,"max_clean_ancilla_leakage_norm":leakage}

def sparse_engine_panel():
    panels=[]
    for total,a,controls,rounds in ((12,4,2,12),(64,29,3,8)):
        c=MixedRadixCompiler(a,3,controls)
        ops=workload(c,rounds,"phase",512+total)
        row={"total_virtual_qubits":total,"data_wires":c.n,"controls":controls,"rounds":rounds,"routes":{}}
        for route in ("binary","adaptive"):
            gs=c.compile(ops,route)
            width,packed=packed_circuit(gs,c.base)
            assert width<=total
            circuit=tuple((g.kind,g.wires) for g in packed)
            times=[]
            for _ in range(5):
                state=SparseQuantum(total,max_support=4096,max_steps=4096)
                h_wires=list(range(c.base)) if total==12 else [0,1,7,13,20,28,29,30,31,32,33]
                for w in h_wires:state.gate("H",w)
                state.gate("S",1);state.gate("CNOT",c.n,2)
                before,h=state.amplitudes()
                expected={}
                for x,(r,i) in before.items():
                    y,sgn=expected_scalar(c,ops,x)
                    expected[y]=(sgn*r,sgn*i)
                t=time.perf_counter()
                state.monomial_circuit(circuit)
                times.append(time.perf_counter()-t)
                assert state.amplitudes()==(expected,h)
                assert sum(state.probabilities().values())==1
            row["routes"][route]={**metrics(gs,c.base),"exact_support":len(before),
                  "amplitude_denominator_exponent":h,
                  "median_replay_seconds":statistics.median(times),
                  "verified_all_supported_complex_amplitudes":True,
                  "explicit_total_virtual_qubits":total}
        print("existing exact SparseQuantum",total,row["routes"]["binary"]["gates"],
              row["routes"]["adaptive"]["gates"],"support",row["routes"]["adaptive"]["exact_support"],
              "median",row["routes"]["binary"]["median_replay_seconds"],row["routes"]["adaptive"]["median_replay_seconds"],flush=True)
        panels.append(row)
    return panels

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    specs=[
        (10,3,1,"shifts"),(10,3,12,"shifts"),(10,3,64,"shifts"),
        (10,3,12,"phase"),(10,3,24,"phase"),(10,3,12,"mixed"),
        (9,5,12,"phase"),(9,7,12,"phase"),(8,9,8,"phase"),
        (62,3,32,"shifts"),(62,3,16,"phase"),(62,3,16,"mixed"),
        (10,3,12,"segmented"),
    ]
    rows=[]
    for run,(a,q,n,kind) in enumerate(specs):
        c=MixedRadixCompiler(a,q,3)
        ops=workload(c,n,kind,1000+run)
        row={"a":a,"q":q,"data_wires":c.n,"modulus":c.modulus,"control_wires":c.controls,
             "operations":len(ops),"workload":kind,"rounds":n,"seed":1000+run,
             "program":[asdict(o) for o in ops],"routes":{}}
        if c.width<64 and c.base<=16:
            inputs=np.arange(1<<c.base,dtype=np.uint64)
            expected=expected_vector(c,ops,inputs)
            row["validation"]="exhaustive signed basis map, including invalid padding"
            row["basis_inputs"]=len(inputs)
        else:
            rng=random.Random(3100+run)
            inputs=[rng.randrange(1<<c.base) for _ in range(128)]
            # Add boundary cases in both valid and padded subspaces.
            inputs += [x|(ctrl<<c.n) for x in (0,c.modulus-1,c.modulus,(1<<c.n)-1) for ctrl in range(8)]
            expected=[expected_scalar(c,ops,x) for x in inputs]
            row["validation"]="sampled signed basis map with edge cases; not exhaustive"
            row["basis_inputs"]=len(inputs)
        compiled={}
        for route in ("binary","crt","adaptive"):
            t=time.perf_counter()
            gs=c.compile(ops,route)
            dt=time.perf_counter()-t
            if isinstance(inputs,np.ndarray):
                got=gate_vector(gs,inputs)
                assert np.array_equal(got[0],expected[0]) and np.array_equal(got[1],expected[1]),(run,route)
            else:
                got=[gate_scalar(gs,x) for x in inputs]
                assert got==expected,(run,route)
            _,standard=standard_gates(gs,c.base)
            busy={}
            for _,ws in standard:
                tick=1+max((busy.get(q,0) for q in ws),default=0)
                for wire in ws:busy[wire]=tick
            row["routes"][route]={**metrics(gs,c.base),"standard_qasm_instructions":len(standard),
                  "standard_qasm_depth":max(busy.values(),default=0),
                  "compile_seconds":dt,"verification":"passed"}
            compiled[route]=gs
        if (a,q,n,kind)==(10,3,24,"phase"):
            for route in ("binary","adaptive"):
                row["routes"][route]["netlist"]=export_qasm(compiled[route],c.base,opt.out/f"12-data-phase-{route}.qasm")
        rows.append(row)
        b,r=row["routes"]["binary"],row["routes"]["adaptive"]
        print(a,q,n,kind,"gates",b["gates"],r["gates"],"Toffoli-like",b["toffoli_like"],r["toffoli_like"],
              "depth",b["logical_depth"],r["logical_depth"],"width",b["active_wires"],r["active_wires"],"checks",row["basis_inputs"],flush=True)
    c=MixedRadixCompiler(2,3,2)
    sv=statevector_test(c,workload(c,5,"mixed",789))
    print("statevector",sv,flush=True)
    result={"scope":"Classical gate-level verification of exact qubit-only reversible circuits, not physical QEC or physical gate performance.",
            "rows":rows,"statevector":sv,"existing_sparse_engine":sparse_engine_panel(),
            "total_signed_basis_route_checks":sum(3*r["basis_inputs"] for r in rows)}
    (opt.out/"mixed_radix_r19_results.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
