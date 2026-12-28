"""Full-unitary terminal reconciler on frozen and fresh circuits."""
import argparse,collections,gzip,json,time
from pathlib import Path
from functools import lru_cache,partial
import numpy as np
from qiskit import QuantumCircuit,transpile,qasm2
from qiskit.quantum_info import Clifford,Statevector
from qiskit.synthesis import synth_clifford_full,synth_clifford_greedy,synth_clifford_layers
from axiom_gtc.reconciled_full_unitary import reconciled_full_unitary_candidates
from axiom_gtc.native_pauli_emission import native_pauli_rows,recover_controlled_phases
from axiom_gtc.continuous_heisenberg import PhaseAngle
from axiom_gtc.full_unitary_portfolio import full_unitary_candidates
from axiom_gtc.rolling_pauli_frame import rolling_full_unitary_candidates
from benchmark_joint_observable_r22 import family,primitive,gate_program,BASIS
from benchmark_full_unitary_r23 import aligned_error,permute
ROOT=Path(__file__).resolve().parents[1]
@lru_cache(maxsize=16384)
def external_synth(n,gates):
    active=sorted({w for row in gates for w in row[1:]})
    if not active:return {"empty":()}
    if len(active)>16:return {}
    index={q:i for i,q in enumerate(active)};q=QuantumCircuit(len(active))
    for op,*w in gates:getattr(q,("cx" if op=="CNOT" else op.lower()))(*(index[i] for i in w))
    cliff=Clifford(q);out={}
    for name,method in (("full",synth_clifford_full),("greedy",synth_clifford_greedy),("layers",synth_clifford_layers)):
        # Layered synthesis can emit nested Clifford blocks; normalize all
        # through a level-zero Clifford-only basis before exact verification.
        z=transpile(method(cliff),basis_gates=["h","s","sdg","x","y","z","cx","cz","swap"],optimization_level=0,qubits_initially_zero=False)
        out[name]=tuple((a.operation.name.upper(),*(active[z.find_bit(w).index] for w in a.qubits)) for a in z.data)
    return out

def native_circuit(n,rows,style):
    q=QuantumCircuit(n)
    for op,*w in native_pauli_rows(n,rows,style=style):
        if op in ("RX","RY","RZ","RXX","RYY","RZZ","CP"):
            a=w[-1];getattr(q,op.lower())(a.as_float() if isinstance(a,PhaseAngle) else a,*w[:-1])
        else:getattr(q,"cx" if op=="CNOT" else op.lower())(*w)
    return q

def metrics(q,refs,ins,seed,arbitrary):
    start=time.perf_counter();c=transpile(q,basis_gates=BASIS,optimization_level=3,seed_transpiler=seed,qubits_initially_zero=not arbitrary)
    n=q.num_qubits;initial=list(c.layout.initial_index_layout(filter_ancillas=True)) if c.layout is not None else list(range(n))
    final=list(c.layout.final_index_layout(filter_ancillas=True)) if c.layout is not None else list(range(n))
    assert sorted(initial)==list(range(n)) and sorted(final)==list(range(n))
    error=max(aligned_error(permute(b,final),Statevector(permute(a,initial)).evolve(c).data) for a,b in zip(ins,refs))
    assert error<1e-7,(seed,n,error)
    counts=dict(c.count_ops())
    return {"cx":int(counts.get("cx",0)),"depth":int(c.depth()),"gates":int(sum(counts.values())),"l2_error_up_to_global_phase":error,"verified_inputs":len(ins),"compile_seconds":time.perf_counter()-start}

def compare(old,prev23=None,prev25=None,*,external=False,holdout=False,native=False):
    q=family(old["family"],old["input_wires"],old["seed"]);n=q.num_qubits
    if n>14:return {"family":old["family"],"wires":n,"scope":"frozen wide circuit excluded"}
    # Fresh inputs explicitly disable clean-ancilla assumptions for every arm.
    import benchmark_joint_observable_r22 as br
    old_transpile=br.transpile
    if holdout:br.transpile=partial(old_transpile,qubits_initially_zero=False)
    try:prim=primitive(q)
    finally:br.transpile=old_transpile
    rng=np.random.default_rng(old["seed"]);zero=np.zeros(1<<n,complex);zero[0]=1.
    v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);ins=[zero,v]
    refs=[Statevector(a).evolve(q).data for a in ins]
    plans=reconciled_full_unitary_candidates(n,prim,windows=(8,16,32,64,128,0),external_synth=external_synth if external else None)
    allroutes={};new={};cache={}
    if holdout:
        prior=full_unitary_candidates(n,prim,windows=(8,16,32,128))
        prior.update(rolling_full_unitary_candidates(n,prim,windows=(8,16,32,128)))
        cases={"original":q,"primitive":gate_program(n,prim),**{k:gate_program(n,r["program"]) for k,r in prior.items()}}
        for name,c in cases.items():
            key=qasm2.dumps(c)
            if key not in cache:cache[key]=metrics(c,refs,ins,old["seed"],True)
            allroutes[name]=cache[key]
        oldbest={}
        for m in ("cx","depth"):
            key=lambda k:(allroutes[k][m],allroutes[k]["depth" if m=="cx" else "cx"],allroutes[k]["gates"])
            oldbest[m]={"candidate":min(prior,key=key),"baseline":min(("original","primitive"),key=key)}
    else:
        allroutes={**prev23["routes"],**prev25["new_routes"]};oldbest={m:prev25[m] for m in ("cx","depth")}
    for name,row in plans.items():
        cases={name:gate_program(n,row["program"])}
        if native:cases.update({name+"_"+style:native_circuit(n,row["program"],style) for style in ("star_high","star_low","tree_high")})
        for route,c in cases.items():
            key=qasm2.dumps(c)
            if key not in cache:cache[key]=metrics(c,refs,ins,old["seed"],holdout)
            new[route]={**cache[key],"selected_window_count":len(row["selected_windows"]),
                       "verified_generators":sum(w["verified_generators"] for w in row["selected_windows"]),
                       "literal_terminal_cx":sum(w["literal_cx"] for w in row["selected_windows"]),
                       "reconciled_terminal_cx":sum(w["reconciled_cx"] for w in row["selected_windows"])}
    if native:
        # Exact native spelling of the original primitive is a distinct
        # baseline control, not a new geometry transformation.
        for style in ("star_high","star_low","tree_high"):
            c=native_circuit(n,prim,style)
            info=metrics(c,refs,ins,old["seed"],holdout)
            new["native_control_"+style]={**info,"selected_window_count":0,"verified_generators":0,"literal_terminal_cx":0,"reconciled_terminal_cx":0}
            _,recovered=recover_controlled_phases(prim)
            if recovered:
                new["phase_recovered_"+style]={**info,"selected_window_count":0,"recovered_controlled_phases":recovered,"verified_generators":0,"literal_terminal_cx":0,"reconciled_terminal_cx":0}
    allroutes.update(new);ans={}
    for m in ("cx","depth"):
        key=lambda k:(allroutes[k][m],allroutes[k]["depth" if m=="cx" else "cx"],allroutes[k]["gates"])
        oldname=oldbest[m]["candidate"];base=oldbest[m].get("baseline",oldbest[m].get("conventional"));pick=min([oldname,*[k for k in new if not k.startswith("native_control_") and (new[k]["selected_window_count"]>0 or new[k].get("recovered_controlled_phases",0)>0)]],key=key)
        a,b,oldval=allroutes[pick][m],allroutes[base][m],allroutes[oldname][m]
        ans[m]={"candidate":pick,"baseline":base,"outcome":"win" if a<b else "tie" if a==b else "loss","vs_r25":"win" if a<oldval else "tie","value":a,"old_value":oldval,"baseline_value":b}
    return {"family":old["family"],"wires":n,"seed":old["seed"],"new_routes":new,**ans}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--start",type=int,default=0);p.add_argument("--limit",type=int,default=24);p.add_argument("--holdout",action="store_true");p.add_argument("--external",action="store_true");p.add_argument("--native",action="store_true");a=p.parse_args()
    f=json.load(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt"));r=json.load(gzip.open(ROOT/"benchmarks/segmented_affine_r23/validation.json.gz","rt"));s=json.load(gzip.open(ROOT/"benchmarks/rolling_frame_r25/validation.json.gz","rt"))
    panel=f["cases"] if not a.holdout else [{"family":name,"input_wires":n,"seed":20270513+137*i} for i,(name,n) in enumerate((("GHZ",7),("QFT",7),("QAOA",8),("hardware_ansatz",8),("random_clifford_t",8),("Grover",6),("coherent_repetition",10),("mixed_radix_arithmetic",8),("spin_dynamics",8),("dense_noncommuting",10)))]
    rows=[]
    for i in range(a.start,min(len(panel),a.start+a.limit)):
        start=time.perf_counter();x=compare(panel[i],r["full_unitary"]["rows"][i] if not a.holdout else None,s["full_unitary"][i] if not a.holdout else None,external=a.external,holdout=a.holdout,native=a.native)
        rows.append(x);a.out.write_text(json.dumps({"scope":"full-unitary frozen comparison or independent fresh panel","external_synthesis":a.external,"native_emission":a.native,"rows":rows},separators=(",",":"),allow_nan=False)+"\n")
        print(i,x["family"],x.get("cx"),x.get("depth"),"sec",round(time.perf_counter()-start,2),flush=True)
