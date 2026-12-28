"""R25 bounded rolling-frame portfolio on frozen R24 and independent inputs."""
import argparse,collections,gzip,json,time
from pathlib import Path
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Pauli as QPauli,Statevector
from qiskit.transpiler import CouplingMap
from axiom_gtc.rolling_pauli_frame import rolling_frame
from axiom_gtc.segmented_observable_compiler import segmented_slice
from axiom_gtc.joint_observable_compiler import commuting_readout,plan_score
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from benchmark_joint_observable_r22 import Case,family,targets,gate_program,counts,qlabel,BASIS
from benchmark_segmented_affine_r23 import outcome
from benchmark_exact_partition_r24 import CONVENTIONAL,append_unique,group_of

ROOT=Path(__file__).resolve().parents[1]
def rolling_candidate(case,group,cut,mode,lookahead):
    obs=tuple(case.obs[i] for i in group)
    s=segmented_slice(case.n,case.primitive,obs,cut)
    rows=s["program"];k=len(rows)
    while k and rows[k-1][0]=="R":k-=1
    if k==len(rows):return
    plan=rolling_frame(case.n,[((x,z),a) for _,x,z,a in rows[k:]],s["readouts"],lookahead=lookahead,mode=mode)
    if not plan["admitted"]:return
    q=gate_program(case.n,rows[:k]+plan["program"])
    chart=commuting_readout(case.n,plan["readouts"])
    for op,*w in chart.gates:getattr(q,op.lower())(*w)
    return q,chart,plan

def verify(case,group,route,q,chart,plan):
    args={"basis_gates":BASIS,"optimization_level":3,"seed_transpiler":case.seed}
    if case.line:args.update(coupling_map=CouplingMap([[i,i+1] for i in range(case.n-1)]+[[i+1,i] for i in range(case.n-1)]),layout_method="trivial",initial_layout=list(range(case.n)))
    if getattr(case,"arbitrary_inputs",False):args["qubits_initially_zero"]=False
    start=time.perf_counter();compiled=transpile(q,**args);compile_seconds=time.perf_counter()-start;m=counts(compiled)
    n=case.n;layout=list(compiled.layout.final_index_layout(filter_ancillas=True)) if compiled.layout is not None else list(range(n))
    initial=list(compiled.layout.initial_index_layout(filter_ancillas=True)) if compiled.layout is not None else list(range(n))
    assert sorted(layout)==list(range(n)) and sorted(initial)==list(range(n))
    if case.line:assert all(abs(compiled.find_bit(inst.qubits[0]).index-compiled.find_bit(inst.qubits[1]).index)==1 for inst in compiled.data if inst.operation.name=="cx")
    ts,refs,rrefs=case.references(group);expected=[]
    for bits,_,_,_ in ts:
        mask=0;sign=1
        for i in bits:mask^=chart.z_masks[i];sign*=chart.signs[i]
        expected.append((sum(1<<layout[i] for i in range(n) if mask>>i&1),sign))
    start=time.perf_counter();err=[]
    if n<=14:
        v=Statevector.from_instruction(compiled)
        err += [abs(sign*float(v.expectation_value(QPauli(qlabel(n,0,mask))).real)-r) for (mask,sign),r in zip(expected,refs)]
        if case.reference_random is not None:
            init=case.init
            if initial!=list(range(n)):
                vs=np.empty(1<<n,complex)
                for x,a in enumerate(init.data):vs[sum(1<<initial[i] for i in range(n) if x>>i&1)]=a
                init=Statevector(vs)
            v=init.evolve(compiled)
            err += [abs(sign*float(v.expectation_value(QPauli(qlabel(n,0,mask))).real)-r) for (mask,sign),r in zip(expected,rrefs)]
    else:
        q=compiled.copy()
        for i,(mask,sign) in enumerate(expected):q.save_expectation_value(QPauli(qlabel(n,0,mask)),list(range(n)),label=f"p{i}")
        res=case.sim.run(q).result();assert res.success
        err += [abs(sign*float(res.data(0)[f"p{i}"])-r) for i,((_,sign),r) in enumerate(zip(expected,refs))]
    e=max(err,default=0.)
    assert e<1e-7,(route,group,n,e)
    return {**m,"route":route,"group":list(group),"verified":True,"verified_products":len(err),"max_error":e,"compile_seconds":compile_seconds,"validation_seconds":time.perf_counter()-start,
            "frame_retained_steps":sum(v["retained"] for v in plan["steps"]),"frame_steps":len(plan["steps"]),"frame_checks":plan["checks"],"frame_gate_conjugations":plan["gate_conjugations"],"final_frame_gate_count":plan["final_frame_gate_count"]}

def variants(case,group,cuts,*,deep=False):
    previews=[]
    for cut in cuts:
        for mode,look in (("cx",2),("depth",2),("cx",6),("depth",6)) if deep else (("cx",2),("depth",4)):
            c=rolling_candidate(case,group,cut,mode,look)
            if c is None:continue
            q,chart,plan=c
            previews.append((f"rolling_{cut}_{mode}_{look}",counts(q),c))
    # Verify all candidates for chosen cuts, not only favorable results.
    return [verify(case,group,route,*c) for route,_,c in previews]

def replay(old,r23,r24):
    q=family(old["family"],old["input_wires"],old["seed"])
    obs=targets(q.num_qubits,old["seed"]);case=Case(q,obs,old["seed"],line=old["line"])
    saved=collections.defaultdict(list)
    for v in old["all_routes"]+r23["new_routes"]+r24["new_route_receipts"]+r24.get("refinement_receipts",[]):append_unique(saved[tuple(v["group"])],[v])
    added=[]
    if case.n<=12:
        groups={(i,) for i in range(6)}
        for j in r24["joint"].values():
            groups.update(tuple(g) for k in ("exact_R24","exact_conventional") for g in j[k]["groups"])
        for g in sorted(groups):
            options=[r for r in saved[g] if r["route"] not in CONVENTIONAL]
            if not options:continue
            cuts={0}
            for m in ("cx","depth"):
                w=min(options,key=lambda v:plan_score(v,m));cuts.add(w.get("cut",0))
            receipts=variants(case,g,sorted(cuts-{len(case.primitive)}),deep=len(g)==1);added+=receipts;append_unique(saved[g],receipts)
    singles=[]
    for i,prev in enumerate(r24["single"]):
        raw=[v for v in saved[(i,)] if v["route"] not in CONVENTIONAL]
        s={"observable":list(obs[i])}
        for m in ("cx","depth"):
            b=prev[m]["base"];w=min(raw,key=lambda v:plan_score(v,m));assert plan_score(w,m)<=plan_score(prev[m]["chosen"],m)
            s[m]={"base":b,"chosen":w,"outcome":outcome(w,b,m),"vs_r24":outcome(w,prev[m]["chosen"],m)}
        singles.append(s)
    jc={}
    for m,prev in r24["joint"].items():
        cat={mask:[v for v in saved[group_of(mask)] if v["verified"]] for mask in commuting_subsets(obs)}
        a=exact_partition(obs,cat,max_settings=prev["settings_budget"],objective=m)
        assert a["admitted"]
        best=a["best"];base=prev["exact_conventional"];assert plan_score(best,m)<=plan_score(prev["exact_R24"],m)
        strict=min((v for v in a["frontier"] if all(v[k]<=base[k] for k in ("cx","total_gates","max_depth","depth_sum","settings"))),key=lambda p:plan_score(p,m))
        jc[m]={"settings_budget":prev["settings_budget"],"exact_conventional":base,"exact_R25":best,"frozen_R24":prev["exact_R24"],"strict_pareto":strict,"outcome":outcome(best,base,m),"vs_r24":outcome(best,prev["exact_R24"],m)}
    return {"family":old["family"],"input_wires":old["input_wires"],"seed":old["seed"],"line":old["line"],"single":singles,"joint":jc,"new_receipts":added,"rolling_scope":case.n<=12}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--start",type=int,default=0);p.add_argument("--limit",type=int,default=24);p.add_argument("--line",action="store_true");a=p.parse_args()
    f=json.load(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt"));r=json.load(gzip.open(ROOT/"benchmarks/segmented_affine_r23/validation.json.gz","rt"));s=json.load(gzip.open(ROOT/"benchmarks/exact_partition_r24/validation.json.gz","rt"))
    key="line_cases" if a.line else "cases";out={key:[]}
    for i in range(a.start,min(len(f[key]),a.start+a.limit)):
        start=time.perf_counter();row=replay(f[key][i],r[key][i],s[key][i]);out[key].append(row)
        print(i,row["family"],row["input_wires"],"CX",collections.Counter(x["cx"]["outcome"] for x in row["single"]),"depth",collections.Counter(x["depth"]["outcome"] for x in row["single"]),"joint",row["joint"]["cx"]["outcome"],"new",len(row["new_receipts"]),round(time.perf_counter()-start,2),flush=True)
        a.out.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
