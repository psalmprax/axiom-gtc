"""Adversarial R19/R20 comparison. Optional Qiskit/PyZX/Aer only for benchmark."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time
import numpy as np
from qiskit import QuantumCircuit, transpile, qasm2
from qiskit.transpiler import CouplingMap
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error
import qiskit,qiskit_aer,pyzx
from axiom_gtc.mixed_radix_circuit import MixedRadixCompiler,Operation,metrics,packed_circuit
from axiom_gtc.mixed_radix_portfolio import compile_semantic_portfolio,normalize_operations
from benchmark_mixed_radix_r19 import expected_vector,gate_vector,expected_scalar,gate_scalar,workload

BASIS=["cx","h","s","sdg","t","tdg","x","z"]
SEED=20261228
def circuit_from_gates(gates,base):
    width,gs=packed_circuit(gates,base)
    qc=QuantumCircuit(width)
    for g in gs:
        if g.kind=="CCZ":
            qc.h(g.wires[-1]);qc.ccx(*g.wires);qc.h(g.wires[-1])
        else:getattr(qc,g.kind.lower())(*g.wires)
    return qc

def qmetrics(qc):
    count=dict(qc.count_ops())
    return {"gates":sum(count.values()),"cx":count.get("cx",0),
            "t":count.get("t",0)+count.get("tdg",0),"depth":qc.depth(),
            "width":qc.num_qubits,"counts":count}

def rank(m):
    return (m["t"],m["cx"],m["depth"],m["gates"])

def global_align(actual,expected):
    ip=np.vdot(expected,actual)
    if abs(ip)==0:return float(np.linalg.norm(actual-expected))
    return float(np.linalg.norm(actual-expected*ip/abs(ip)))

def validate_external(qc,c,ops,seed,max_dense=13):
    # For modest widths compare two arbitrary normalized complex states on
    # ALL data/control basis inputs, with clean ancillas. For larger widths
    # independently verify coherent selected amplitudes via exact MPS (no
    # truncation), and their total probability; no exponentially dense vector.
    rng=np.random.default_rng(seed)
    if qc.num_qubits<=max_dense:
        errors=[]; leakage=[]
        for _ in range(2):
            v=rng.normal(size=1<<c.base)+1j*rng.normal(size=1<<c.base)
            v=v/np.linalg.norm(v)
            full=np.zeros(1<<qc.num_qubits,complex);full[:len(v)]=v
            expected=np.zeros_like(full)
            for x,amp in enumerate(v):
                y,s=expected_scalar(c,ops,x);expected[y]=s*amp
            got=np.asarray(Statevector(full).evolve(qc).data)
            errors.append(global_align(got,expected))
            leakage.append(float(np.linalg.norm(got[len(v):])))
        return {"method":"two dense complex clean-ancilla input superpositions",
                "max_l2_up_to_global_phase":max(errors),"max_ancilla_leakage":max(leakage),
                "passed":max(errors)<1e-8 and max(leakage)<1e-8}
    if qc.num_qubits>32:
        # External resource counting only on wide circuits. The internal
        # exact signed-basis checks are separate and do not certify its
        # external conversion.
        return {"method":"not independently simulated: external width cap","passed":None}
    prep=QuantumCircuit(qc.num_qubits)
    hbits=sorted({0,c.a,c.n})
    anchor=random.Random(seed).randrange(1<<c.base)
    for bit in hbits:anchor&=~(1<<bit)
    for bit in range(c.base):
        if anchor>>bit&1:prep.x(bit)
    for bit in hbits:prep.h(bit)
    prep.s(hbits[0])
    placements={}
    for mask in range(1<<len(hbits)):
        x=anchor|sum(1<<bit for j,bit in enumerate(hbits) if mask>>j&1)
        y,sgn=expected_scalar(c,ops,x)
        placements[y]=sgn*(1j if mask&1 else 1)/np.sqrt(1<<len(hbits))
    full=prep.compose(qc)
    keys=sorted(placements)
    # Contract selected amplitudes directly from the Aer MPS snapshot.
    # Aer 0.17.2 save_amplitudes returned zeros on a >20-wire case even
    # when sampled computational outputs were correct; do not rely on it.
    full.save_matrix_product_state(label="check")
    result=AerSimulator(method="matrix_product_state",matrix_product_state_truncation_threshold=0,
                        max_parallel_threads=1).run(full).result()
    if not result.success:raise RuntimeError("Aer execution failed")
    tensors,weights=result.data(0)["check"]
    def amplitude(k):
        v=np.array([[1+0j]])
        for i,pair in enumerate(tensors):
            v=v@np.asarray(pair[(k>>i)&1])
            if i<len(weights):v=v*np.asarray(weights[i])
        return v.item()
    got=np.array([amplitude(k) for k in keys])
    env=np.array([[1+0j]])
    for i,pair in enumerate(tensors):
        env=sum(np.asarray(m).conj().T@env@np.asarray(m) for m in pair)
        if i<len(weights):
            w=np.asarray(weights[i])
            env=w[:,None]*env*w[None,:]
    norm=float(env.item().real)
    expected=np.array([placements[x] for x in keys])
    err=global_align(got,expected);mass=float(np.vdot(got,got).real)
    return {"method":"Aer MPS snapshot, independent selected amplitude and norm contractions",
            "l2_up_to_global_phase":err,"expected_support_mass":mass,
            "norm_squared":norm,
            "passed":err<1e-7 and abs(mass-1)<1e-7 and abs(norm-1)<1e-7}

def external(qc,c,ops,seed,with_zx):
    arms={};circuits={}
    t=time.perf_counter()
    out=transpile(qc,basis_gates=BASIS,optimization_level=3,seed_transpiler=seed)
    arms["qiskit_o3"]={**qmetrics(out),"compile_seconds":time.perf_counter()-t}
    circuits["qiskit_o3"]=out
    if with_zx:
        t=time.perf_counter()
        try:
            z=pyzx.Circuit.from_qasm(qasm2.dumps(qc)).to_basic_gates()
            zopt=pyzx.optimize.full_optimize(z,quiet=True)
            out2=qasm2.loads(zopt.to_qasm(),custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
            out2=transpile(out2,basis_gates=BASIS,optimization_level=3,seed_transpiler=seed)
            arms["pyzx_then_qiskit_o3"]={**qmetrics(out2),"compile_seconds":time.perf_counter()-t}
            circuits["pyzx_then_qiskit_o3"]=out2
        except Exception as e:
            arms["pyzx_then_qiskit_o3"]={"error":f"{type(e).__name__}: {e}"}
    for name,q in circuits.items():
        try:
            arms[name]["verification"]=validate_external(q,c,ops,seed+7)
        except Exception as e:
            arms[name]["verification"]={"method":"execution error","passed":False,"error":str(e)}
    valid=[k for k in circuits if arms[k]["verification"]["passed"] is not False]
    if not valid:
        return arms,None,None
    chosen=min(valid,key=lambda k:rank(arms[k]))
    return arms,chosen,circuits[chosen]

def internal_check(c,ops,gs,seed):
    if c.base<=16 and c.width<64:
        inputs=np.arange(1<<c.base,dtype=np.uint64)
        expected=expected_vector(c,ops,inputs)
        got=gate_vector(gs,inputs)
        assert np.array_equal(got[0],expected[0]) and np.array_equal(got[1],expected[1])
        return len(inputs),"exhaustive signed basis"
    rng=random.Random(seed)
    inputs=[rng.randrange(1<<c.base) for _ in range(128)]
    for x in inputs:
        assert gate_scalar(gs,x)==expected_scalar(c,ops,x)
    return len(inputs),"sampled signed basis"

def panels():
    rows=[]
    # Fresh adversarial controls and previously frozen representative programs.
    c=MixedRadixCompiler(4,3,2)
    rows += [
      ("identity_period",c,(Operation("add",4,0),)*3,True),
      ("repeated_binary_shift",c,(Operation("add",0,0),)*8,True),
      ("commuting_two_controls",c,(Operation("add",1,0),Operation("add",1,1))*8,True),
      ("cancelled_residue_phase",c,(Operation("residue",1),)*2,True),
      ("single_shift",c,(Operation("add",0,0),),True),
      ("pure_binary_phase",c,(Operation("binary_phase",4),Operation("binary_phase",0)),True),
      ("small_phase_heavy",c,workload(c,8,"phase",721),True),
      ("small_mixed",c,workload(c,8,"mixed",722),True),
    ]
    for q in (3,5,7,9):
        a=4 if q==3 else 3
        cc=MixedRadixCompiler(a,q,2)
        for j in range(2):
            kind="phase" if j==0 else "shifts"
            rows.append((f"fresh_{q}_{kind}",cc,workload(cc,10,kind,802+q*7+j),True))
    here=Path(__file__).resolve().parents[1]
    frozen=json.loads((here/"benchmarks/mixed_radix_r19/mixed_radix_r19_results.json").read_text())
    for i,r in enumerate(frozen["rows"]):
        if i not in (2,4,5,6,9,10,12):continue
        cc=MixedRadixCompiler(r["a"],r["q"],r["control_wires"])
        ops=tuple(Operation(**o) for o in r["program"])
        rows.append((f"r19_frozen_{i}_{r['workload']}",cc,ops,i in (4,12)))
    return rows

def compare_one(name,c,ops,with_zx,seed):
    p0=compile_semantic_portfolio(c,ops,allow_crt=False)
    p1=compile_semantic_portfolio(c,ops,allow_crt=True)
    # Exact same algorithmic normalization is afforded to both arms.
    routes={"frozen_binary":c.compile(ops,"binary"),"frozen_r19":c.compile(ops,"adaptive"),
            "strong_conventional":p0.gates,"r20_portfolio":p1.gates}
    row={"name":name,"a":c.a,"q":c.q,"data_wires":c.n,"controls":c.controls,
         "operations":[asdict(o) for o in ops],
         "normalized_operation_count":len(normalize_operations(c,ops)),
         "strong_conventional_choice":p0.route,"r20_choice":p1.route,
         "routes":{}}
    with_zx=with_zx and max(map(len,routes.values()))<=600
    row["pyzx_case_admitted"]=with_zx
    row["pyzx_case_budget"]="both arms: at most 600 source gates; larger cases Qiskit only"
    seen={}
    chosen_circuits={}
    for route,gs in routes.items():
        count,how=internal_check(c,ops,gs,seed)
        m=metrics(gs,c.base)
        key=tuple(gs)
        if key in seen:
            ext,choice,chosen=seen[key]
        else:
            qc=circuit_from_gates(gs,c.base)
            ext,choice,chosen=external(qc,c,ops,seed,with_zx)
            seen[key]=(ext,choice,chosen)
        row["routes"][route]={**m,"internal_verification":how,"basis_checks":count,
                              "external":ext,"external_choice":choice}
        chosen_circuits[route]=chosen
    def select(names):
        options=[]
        for name in names:
            r=row["routes"][name]
            if r["external_choice"]:
                options.append((name,r["external"][r["external_choice"]]))
        return min(options,key=lambda pair:rank(pair[1])) if options else (None,None)
    bn,bm=select(("frozen_binary","strong_conventional"))
    row["best_conventional_external_route"]=bn
    chosen_circuits["best_conventional_external"]=chosen_circuits.get(bn)
    for route in ("frozen_r19","r20_portfolio"):
        r=row["routes"][route]
        if r["external_choice"] and bm:
            rm=r["external"][r["external_choice"]]
            row[f"{route}_versus_conventional"]={
                "T":rm["t"]-bm["t"],"CX":rm["cx"]-bm["cx"],"depth":rm["depth"]-bm["depth"],
                "rank":"win" if rank(rm)<rank(bm) else ("loss" if rank(rm)>rank(bm) else "tie"),
                "validated_both":rm["verification"]["passed"] is True and bm["verification"]["passed"] is True}
    pn,pm=select(tuple(row["routes"]))
    row["best_external_portfolio_route"]=pn
    row["external_portfolio_rank"]="win" if bm and pm and rank(pm)<rank(bm) else "tie" if bm and pm else "unverified"
    return row,chosen_circuits

def noise_panel(adversarial=False):
    c=MixedRadixCompiler(2,3,1)
    ops=(Operation("add",2,0),)*3 if adversarial else workload(c,5,"phase",911)
    row,chosen=compare_one("density_matrix_identity" if adversarial else "density_matrix_small",c,ops,True,SEED+99)
    width=max(qc.num_qubits for qc in chosen.values() if qc is not None)
    if width>10:raise RuntimeError("density cap exceeded")
    rng=np.random.default_rng(44)
    v=rng.normal(size=1<<c.base)+1j*rng.normal(size=1<<c.base);v/=np.linalg.norm(v)
    # Same fixed coherent product-state preparation for all circuits. No
    # noise on preparation: set the ideal statevector as initial state.
    # Density matrix expected fidelity with full ancilla restoration.
    full=np.zeros(1<<width,complex);full[:len(v)]=v
    expected=np.zeros_like(full)
    for x,amp in enumerate(v):
        y,s=expected_scalar(c,ops,x);expected[y]=amp*s
    noise_rows=[]
    for p in (0.,0.001,0.005):
        n=NoiseModel()
        if p:
            n.add_all_qubit_quantum_error(depolarizing_error(p,2),["cx"])
            n.add_all_qubit_quantum_error(depolarizing_error(p/10,1),[x for x in BASIS if x!="cx"])
        sims={}
        for name in ("best_conventional_external","frozen_r19","r20_portfolio"):
            qc=chosen[name]
            if qc is None:continue
            prog=QuantumCircuit(width)
            prog.set_density_matrix(np.outer(full,full.conj()))
            prog.compose(qc,qubits=list(range(qc.num_qubits)),inplace=True)
            prog.save_density_matrix(label="rho")
            r=AerSimulator(method="density_matrix",noise_model=n,max_parallel_threads=1).run(prog).result()
            if not r.success:raise RuntimeError("density simulation failed")
            density=np.asarray(r.data(0)["rho"])
            fidelity=float(np.vdot(expected,density@expected).real)
            sims[name]=fidelity
            if p==0:assert abs(fidelity-1)<1e-8
        noise_rows.append({"cx_depolarizing_probability":p,"single_qubit_probability":p/10,"fidelities":sims})
    return {"circuit_evidence":row,"model":"unencoded homogeneous depolarizing channels after gates; noiseless preparation/readout; not QEC or hardware",
            "rows":noise_rows}

def line_routing_panel():
    c=MixedRadixCompiler(3,3,2)
    ops=workload(c,6,"phase",1771)
    p0=compile_semantic_portfolio(c,ops,allow_crt=False)
    p1=compile_semantic_portfolio(c,ops,allow_crt=True)
    source={"conventional":circuit_from_gates(p0.gates,c.base),
            "r20":circuit_from_gates(p1.gates,c.base)}
    width=max(q.num_qubits for q in source.values())
    coupling=CouplingMap([[i,i+1] for i in range(width-1)]+[[i+1,i] for i in range(width-1)])
    rng=np.random.default_rng(SEED)
    input_state=rng.normal(size=1<<c.base)+1j*rng.normal(size=1<<c.base)
    input_state/=np.linalg.norm(input_state)
    init=np.zeros(1<<width,complex);init[:len(input_state)]=input_state
    rows={}
    for name,qc in source.items():
        padded=QuantumCircuit(width);padded.compose(qc,inplace=True)
        routed=transpile(padded,basis_gates=BASIS,coupling_map=coupling,
                         initial_layout=list(range(width)),layout_method="trivial",
                         optimization_level=3,seed_transpiler=SEED)
        layout=routed.layout.final_index_layout(filter_ancillas=True)
        assert sorted(layout)==list(range(width))
        expected=np.zeros_like(init)
        for x,amp in enumerate(input_state):
            y,sgn=expected_scalar(c,ops,x)
            mapped=sum(1<<layout[i] for i in range(width) if y>>i&1)
            expected[mapped]=sgn*amp
        error=global_align(Statevector(init).evolve(routed).data,expected)
        assert error<1e-8
        assert all(abs(routed.find_bit(g.qubits[0]).index-routed.find_bit(g.qubits[1]).index)==1
                   for g in routed.data if g.operation.name=="cx")
        rows[name]={**qmetrics(routed),"final_layout":layout,"verification_l2":error}
    return {"scope":"same bidirectional line, fixed identity initial placement, final layout accounted",
            "rows":rows}


def non_domain():
    # R19 is an arithmetic dialect, not a universal circuit parser.
    rows=[]
    ghz=QuantumCircuit(8);ghz.h(0)
    for i in range(7):ghz.cx(i,i+1)
    qft=QuantumCircuit(6)
    for i in range(6):
        qft.h(i)
        for j in range(i+1,6):qft.cp(np.pi/(2**(j-i)),j,i)
    for i in range(3):qft.swap(i,5-i)
    v=QuantumCircuit(6);rng=random.Random(44)
    for i in range(6):
        v.ry(rng.random(),i);v.rz(rng.random(),i)
        if i:v.cx(i-1,i)
    cl=QuantumCircuit(6)
    for _ in range(40):
        a=rng.randrange(6);b=(a+1+rng.randrange(5))%6
        if rng.randrange(3)==0:cl.cx(a,b)
        else:getattr(cl,rng.choice(["h","t","s","x"]))(a)
    for name,q in (("GHZ",ghz),("QFT",qft),("variational_rotation",v),("random_clifford_t",cl)):
        basis=["cx","rz","sx","x"]
        a=transpile(q,basis_gates=basis,optimization_level=3,seed_transpiler=SEED)
        error=global_align(Statevector.from_instruction(a).data,Statevector.from_instruction(q).data)
        assert error<1e-8
        rows.append({"name":name,"qiskit":qmetrics(a),"r19":"unsupported dialect; unchanged fallback to same Qiskit path",
                     "statevector_error":error,"advantage_claim":False})
    return rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--skip-noise",action="store_true")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--skip-outside",action="store_true")
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    data={"versions":{"qiskit":qiskit.__version__,"pyzx":pyzx.__version__,"aer":qiskit_aer.__version__,
                      "numpy":np.__version__},"basis":BASIS,
          "objective":"lexicographic T-count, CX-count, depth, total gates; equal all-to-all basis; no hardware routing",
          "rows":rows}
    for i,(name,c,ops,zx) in enumerate(panels()):
        if i<args.start:continue
        if args.limit is not None and i>=args.limit:break
        row,_=compare_one(name,c,ops,zx,SEED+i)
        rows.append(row)
        print(name,row["strong_conventional_choice"],row["r20_choice"],
              row.get("frozen_r19_versus_conventional"),row.get("r20_portfolio_versus_conventional"),flush=True)
        args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    if not args.skip_outside:
        data["outside_dialect"]=non_domain()
        data["routed_line_panel"]=line_routing_panel()
    if not args.skip_noise:
        data["noise_panel"]=noise_panel()
        data["noise_adversarial"]=noise_panel(adversarial=True)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
