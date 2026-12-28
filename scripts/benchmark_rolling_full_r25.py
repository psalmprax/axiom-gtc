"""Full-unitary comparison of rolling windows against frozen R23 receipts."""
import argparse,collections,gzip,json,time
from pathlib import Path
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from axiom_gtc.rolling_pauli_frame import rolling_full_unitary_candidates
from benchmark_joint_observable_r22 import family,primitive,gate_program,BASIS
from benchmark_full_unitary_r23 import aligned_error,permute
ROOT=Path(__file__).resolve().parents[1]
def compare(old,prev):
    qc=family(old["family"],old["input_wires"],old["seed"]);n=qc.num_qubits
    if n>14:return {"family":old["family"],"wires":n,"scope":"not dense verified"}
    p=primitive(qc);plans=rolling_full_unitary_candidates(n,p)
    rng=np.random.default_rng(old["seed"]);zero=np.zeros(1<<n,complex);zero[0]=1.
    v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v);ins=[zero,v]
    refs=[Statevector(a).evolve(qc).data for a in ins];out={};cache={}
    from qiskit import qasm2
    for name,row in plans.items():
        q=gate_program(n,row["program"]);key=qasm2.dumps(q)
        if key in cache:out[name]=cache[key];continue
        start=time.perf_counter();c=transpile(q,basis_gates=BASIS,optimization_level=3,seed_transpiler=old["seed"])
        initial=list(c.layout.initial_index_layout(filter_ancillas=True)) if c.layout is not None else list(range(n))
        final=list(c.layout.final_index_layout(filter_ancillas=True)) if c.layout is not None else list(range(n))
        err=max(aligned_error(permute(b,final),Statevector(permute(a,initial)).evolve(c).data) for a,b in zip(ins,refs))
        assert err<1e-7,(old["family"],name,err)
        count=dict(c.count_ops());r={"cx":int(count.get("cx",0)),"depth":int(c.depth()),"gates":int(sum(count.values())),"l2_error_up_to_global_phase":err,"verified_inputs":2,"compile_seconds":time.perf_counter()-start,"transported_windows":row["transported_windows"]}
        cache[key]=r;out[name]=r
    allroutes={**prev["routes"],**out};ans={}
    for m in ("cx","depth"):
        key=lambda k:(allroutes[k][m],allroutes[k]["depth" if m=="cx" else "cx"],allroutes[k]["gates"])
        pick=min([prev[m]["candidate"],*out],key=key);base=prev[m]["conventional"]
        ans[m]={"candidate":pick,"baseline":base,"outcome":"win" if allroutes[pick][m]<allroutes[base][m] else "loss" if allroutes[pick][m]>allroutes[base][m] else "tie","vs_r23":"win" if allroutes[pick][m]<allroutes[prev[m]["candidate"]][m] else "tie","value":allroutes[pick][m]}
    return {"family":old["family"],"wires":n,"seed":old["seed"],"new_routes":out,**ans}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    f=json.load(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt"));r=json.load(gzip.open(ROOT/"benchmarks/segmented_affine_r23/validation.json.gz","rt"))
    rows=[]
    for i,(old,prev) in enumerate(zip(f["cases"],r["full_unitary"]["rows"])):
        x=compare(old,prev);rows.append(x);a.out.write_text(json.dumps({"rows":rows},separators=(",",":"),allow_nan=False)+"\n")
        print(i,x["family"],x.get("cx"),x.get("depth"),flush=True)
