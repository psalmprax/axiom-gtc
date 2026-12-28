"""Full-state, not observable-only, unitary portfolio comparison."""
import argparse,gzip,json,time
from pathlib import Path
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from axiom_gtc.full_unitary_portfolio import full_unitary_candidates
from benchmark_joint_observable_r22 import family,primitive,gate_program,BASIS
ROOT=Path(__file__).resolve().parents[1]

def aligned_error(a,b):
    d=np.vdot(a,b)
    if abs(d)==0:return float(np.linalg.norm(a-b))
    return float(np.linalg.norm(b-a*d/abs(d)))
def permute(v,layout):
    n=len(layout)
    if layout==list(range(n)):return v
    result=np.empty_like(v)
    for x,amp in enumerate(v):
        y=sum(1<<layout[i] for i in range(n) if x>>i&1)
        result[y]=amp
    return result

def one(old):
    qc=family(old["family"],old["input_wires"],old["seed"]);n=qc.num_qubits
    if n>14:return {"family":old["family"],"wires":n,"seed":old["seed"],"scope":"not dense full-state verified at this width"}
    prim=primitive(qc);plans=full_unitary_candidates(n,prim,windows=(8,16,32,128))
    rng=np.random.default_rng(old["seed"])
    zero=np.zeros(1<<n,complex);zero[0]=1.
    v=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);v/=np.linalg.norm(v)
    ins=[zero,v]
    refs=[Statevector(a).evolve(qc).data for a in ins]
    cases={"original":qc,"primitive":gate_program(n,prim)}
    cases.update({k:gate_program(n,a["program"]) for k,a in plans.items()})
    out={};cache={}
    for name,q in cases.items():
        # All candidate circuits use the same basis and optimizer.
        from qiskit import qasm2
        key=qasm2.dumps(q)
        if key in cache:
            out[name]=dict(cache[key]);continue
        t=time.perf_counter();compiled=transpile(q,basis_gates=BASIS,optimization_level=3,seed_transpiler=old["seed"])
        elapsed=time.perf_counter()-t
        initial=list(compiled.layout.initial_index_layout(filter_ancillas=True)) if compiled.layout is not None else list(range(n))
        final=list(compiled.layout.final_index_layout(filter_ancillas=True)) if compiled.layout is not None else list(range(n))
        assert sorted(initial)==list(range(n)) and sorted(final)==list(range(n))
        errors=[]
        for a,b in zip(ins,refs):
            v=Statevector(permute(a,initial)).evolve(compiled).data
            errors.append(aligned_error(permute(b,final),v))
        assert max(errors)<1e-7,(old["family"],name,errors)
        counts=dict(compiled.count_ops())
        out[name]={"cx":counts.get("cx",0),"depth":compiled.depth(),"gates":sum(counts.values()),
                   "l2_error_up_to_global_phase":max(errors),"verified_inputs":2,"compile_seconds":elapsed}
        cache[key]=out[name]
    result={"family":old["family"],"wires":n,"seed":old["seed"],"routes":out}
    for metric in ("cx","depth"):
        key=lambda k:(out[k][metric],out[k]["depth" if metric=="cx" else "cx"],out[k]["gates"])
        conventional=min(("original","primitive"),key=key)
        best=min(plans,key=key)
        delta=out[best][metric]-out[conventional][metric]
        result[metric]={"conventional":conventional,"candidate":best,"outcome":"win" if delta<0 else "tie" if delta==0 else "loss"}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    p.add_argument("--start",type=int,default=0);p.add_argument("--limit",type=int)
    a=p.parse_args()
    frozen=json.loads(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt").read())
    rows=[]
    for i,old in enumerate(frozen["cases"]):
        if i<a.start:continue
        if a.limit is not None and i>=a.limit:break
        row=one(old);rows.append(row);print(i,row["family"],row.get("cx"),row.get("depth"),flush=True)
        a.out.write_text(json.dumps({"scope":"full-state equivalence up to global phase against native Qiskit original; 64-wire cases not dense validated","rows":rows},separators=(",",":"),allow_nan=False)+"\n")
