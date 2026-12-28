"""Fresh, modeled gate-local noisy full-unitary execution, no FT claim."""
import argparse,json,random
from pathlib import Path
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error,amplitude_damping_error
from axiom_gtc.full_unitary_portfolio import full_unitary_candidates
from axiom_gtc.rolling_pauli_frame import rolling_full_unitary_candidates
from axiom_gtc.reconciled_full_unitary import reconciled_full_unitary_candidates
from benchmark_joint_observable_r22 import family,primitive,gate_program,BASIS
from benchmark_reconciled_full_r26 import native_circuit
from benchmark_full_unitary_r23 import aligned_error,permute

def choose(q,seed):
    n=q.num_qubits;prim=primitive(q)
    old=full_unitary_candidates(n,prim);old.update(rolling_full_unitary_candidates(n,prim))
    new=reconciled_full_unitary_candidates(n,prim)
    conventional={"original":q,"primitive":gate_program(n,prim)}
    conventional.update({"native_control_"+style:native_circuit(n,prim,style) for style in ("star_high","star_low","tree_high")})
    oldq={k:gate_program(n,r["program"]) for k,r in old.items()}
    newq={}
    for k,r in new.items():
        if not r["selected_windows"]:continue
        newq[k]=gate_program(n,r["program"])
        for style in ("star_high","star_low","tree_high"):newq[k+"_"+style]=native_circuit(n,r["program"],style)
    arms={}
    for label,qs in (("conventional",conventional),("r25_like",{**conventional,**oldq}),("r26",{**conventional,**oldq,**newq})):
        def compile_one(item):
            name,x=item;c=transpile(x,basis_gates=BASIS,optimization_level=3,seed_transpiler=seed,qubits_initially_zero=False)
            k=(int(c.count_ops().get("cx",0)),c.depth(),len(c.data))
            return k,name,c
        cost,name,c=min((compile_one(v) for v in qs.items()),key=lambda z:z[0])
        arms[label]=(name,c,cost)
    return arms

def noise(n,p,profile,seed):
    model=NoiseModel()
    if not p:return model
    if profile=="uniform":
        model.add_all_qubit_quantum_error(depolarizing_error(p,2),["cx"])
        model.add_all_qubit_quantum_error(depolarizing_error(p/10,1),["sx","x","rz"])
    else:
        rng=random.Random(seed)
        for i in range(n):
            model.add_quantum_error(amplitude_damping_error(p*rng.uniform(.025,.15)),["sx","x"],[i])
            for j in range(n):
                if i!=j:model.add_quantum_error(depolarizing_error(p*rng.uniform(.5,1.5),2),["cx"],[i,j])
        # RZ modeled as virtual and noiseless in this second channel.
    return model

def one(name,n,seed):
    q=family(name,n,seed);n=q.num_qubits;arms=choose(q,seed)
    ref=Statevector.from_instruction(q).data
    receipts={}
    for arm,(route,c,cost) in arms.items():
        final=list(c.layout.final_index_layout(filter_ancillas=True)) if c.layout is not None else list(range(n))
        expected=permute(ref,final);err=aligned_error(expected,Statevector.from_instruction(c).data);assert err<1e-7
        receipts[arm]={"route":route,"cx":cost[0],"depth":cost[1],"gates":cost[2],"ideal_error":err}
    profiles=[]
    for profile,p in (("uniform",0.),("uniform",.001),("uniform",.005),("heterogeneous",.001),("heterogeneous",.005)):
        model=noise(n,p,profile,seed);sim=AerSimulator(method="density_matrix",noise_model=model,max_parallel_threads=1)
        vals={}
        for arm,(route,c,cost) in arms.items():
            final=list(c.layout.final_index_layout(filter_ancillas=True)) if c.layout is not None else list(range(n))
            target=permute(ref,final);run=c.copy();run.save_density_matrix()
            result=sim.run(run).result();assert result.success
            dm=np.asarray(result.data(0)["density_matrix"]);f=float(np.vdot(target,dm@target).real)
            if p==0:assert abs(f-1)<1e-7
            vals[arm]=f
        profiles.append({"profile":profile,"p":p,"fidelity":vals})
    return {"family":name,"wires":n,"seed":seed,"arms":receipts,"profiles":profiles}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[]
    for i,(name,n) in enumerate((("QFT",6),("QAOA",6),("hardware_ansatz",6),("Grover",4),("spin_dynamics",6),("dense_noncommuting",6))):
        r=one(name,n,20270803+71*i);rows.append(r)
        a.out.write_text(json.dumps({"scope":"fresh modeled full-state gate-local noise, no idle/readout/hardware validation","rows":rows},separators=(",",":"),allow_nan=False)+"\n")
        print(name,r["arms"],r["profiles"][-1],flush=True)
