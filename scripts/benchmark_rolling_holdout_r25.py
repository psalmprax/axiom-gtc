"""Fresh preregistered seeds and fixed search policy, same readout gate basis.

Every compatible subset gets the three conventional routes and rolling
variants at cuts 0, quarter and half. No adaptive label-based selection.
Frozen R24 replay is separate and is the only panel used for the rating.
"""
import argparse,collections,json,time
from pathlib import Path
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from axiom_gtc.joint_observable_compiler import plan_score
import benchmark_joint_observable_r22 as frozen_benchmark
from benchmark_joint_observable_r22 import family,targets,Case
from functools import partial
# A fresh Grover case exposed that Qiskit defaults permit clean-ancilla
# optimizations, incompatible with arbitrary coherent probes. Disable this
# assumption for every arm of the entire fresh panel. Preserve old receipts.
frozen_benchmark.transpile=partial(frozen_benchmark.transpile,qubits_initially_zero=False)
from benchmark_segmented_affine_r23 import outcome
from benchmark_exact_partition_r24 import CONVENTIONAL,group_of
from benchmark_rolling_frame_r25 import variants

PANEL=(("GHZ",7),("QFT",7),("QAOA",9),("hardware_ansatz",10),("random_clifford_t",9),
       ("Grover",6),("coherent_repetition",10),("mixed_radix_arithmetic",8),
       ("spin_dynamics",9),("dense_noncommuting",10),("QFT",6),("QAOA",6))
SEED=20270319
def one(i):
    name,n=PANEL[i];seed=SEED+173*i;q=family(name,n,seed);obs=targets(q.num_qubits,seed)
    case=Case(q,obs,seed,line=i>=10);case.arbitrary_inputs=True
    conv={};active={};new=[]
    for mask in commuting_subsets(obs):
        g=group_of(mask)
        conv[mask]=[case.run(g,r) for r in sorted(CONVENTIONAL)]
        # Keep the independent fixed global Clifford slice as additional
        # nonconventional baseline, using the exact same native gate basis.
        s=case.run(g,"r21_slice" if len(g)==1 else "r22_joint")
        cuts=sorted({0,len(case.primitive)//4,len(case.primitive)//2}-{len(case.primitive)})
        newrows=variants(case,g,cuts)
        new+=newrows
        active[mask]=conv[mask]+[s]+newrows
    singles=[]
    for i in range(len(obs)):
        s={}
        for m in ("cx","depth"):
            base=min(conv[1<<i],key=lambda v:plan_score(v,m))
            other=[r for r in active[1<<i] if r["route"] not in CONVENTIONAL]
            newbest=min(other,key=lambda v:plan_score(v,m))
            rolling=[r for r in other if r["route"].startswith("rolling_")]
            rbest=min(rolling,key=lambda v:plan_score(v,m)) if rolling else None
            s[m]={"base":base,"chosen":newbest,"outcome":outcome(newbest,base,m),"rolling_only":rbest,"rolling_outcome":outcome(rbest,base,m) if rbest else "unavailable"}
        singles.append(s)
    jc={}
    for m in ("cx","depth"):
        base=exact_partition(obs,conv,max_settings=3,objective=m)["best"]
        win=exact_partition(obs,active,max_settings=3,objective=m)["best"]
        jc[m]={"baseline":base,"rolling_portfolio":win,"outcome":outcome(win,base,m)}
    return {"family":name,"input_wires":q.num_qubits,"seed":seed,"line":case.line,"single":singles,"joint":jc,
            "new_receipts":new,"verified_groups":len(conv),"conventional_receipts":[v for a in conv.values() for v in a]}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--start",type=int,default=0);p.add_argument("--limit",type=int,default=12);a=p.parse_args()
    rows=[]
    for i in range(a.start,min(len(PANEL),a.start+a.limit)):
        start=time.perf_counter();r=one(i);rows.append(r);a.out.write_text(json.dumps({"scope":"fixed new seeds, exact conventional subsets, fixed rolling cuts", "cases":rows},separators=(",",":"),allow_nan=False)+"\n")
        print(i,r["family"],r["input_wires"],collections.Counter(s["cx"]["outcome"] for s in r["single"]),collections.Counter(s["depth"]["outcome"] for s in r["single"]),"joint",r["joint"]["cx"]["outcome"],"new",len(r["new_receipts"]),round(time.perf_counter()-start,2),flush=True)
