"""Re-emit selected frozen R25 observable routes with exact native Pauli gates.

The new spelling is evaluated through the same independent readout checks.
Retain all prior raw routes. Native-only conventional operator cone controls
are also verified, but are not credited as geometry candidates.
"""
import argparse,collections,gzip,json,time
from pathlib import Path
from axiom_gtc.rolling_pauli_frame import rolling_frame
from axiom_gtc.segmented_observable_compiler import segmented_slice
from axiom_gtc.joint_observable_compiler import commuting_readout,primitive_operator_cone,joint_observable_slice,plan_score
from axiom_gtc.continuous_heisenberg import observable_slice
from axiom_gtc.pauli_subspace_compiler import compact_pauli_blocks
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from benchmark_joint_observable_r22 import Case,family,targets
from benchmark_segmented_affine_r23 import outcome
from benchmark_exact_partition_r24 import CONVENTIONAL,append_unique,group_of
from benchmark_rolling_frame_r25 import verify
from benchmark_reconciled_full_r26 import native_circuit
ROOT=Path(__file__).resolve().parents[1]
def route_rows(case,g,route):
    obs=tuple(case.obs[i] for i in g);dummy={"steps":(),"checks":0,"gate_conjugations":0,"final_frame_gate_count":0}
    if route.startswith("rolling_"):
        _,cut,mode,look=route.split("_");cut=int(cut);look=int(look)
        s=segmented_slice(case.n,case.primitive,obs,cut);rows=s["program"];k=len(rows)
        while k and rows[k-1][0]=="R":k-=1
        if k==len(rows):return
        plan=rolling_frame(case.n,[((x,z),a) for _,x,z,a in rows[k:]],s["readouts"],lookahead=look,mode=mode)
        if not plan["admitted"]:return
        return rows[:k]+plan["program"],plan["readouts"],plan
    if route.startswith("segment_") or route.startswith("block_segment_"):
        cut=int(route.rsplit("_",1)[1])
        if cut==len(case.primitive):
            s={"program":primitive_operator_cone(case.n,case.primitive,obs)["program"],"readouts":tuple((p,1) for p in obs)}
        else:s=segmented_slice(case.n,case.primitive,obs,cut)
        rows=s["program"]
        if route.startswith("block_"):rows=compact_pauli_blocks(case.n,rows,max_candidate_checks=1024)["program"]
        return rows,s["readouts"],dummy
    if route=="r21_slice":
        s=observable_slice(case.compiled,*obs[0]);return tuple(("R",*p,a) for p,a in s["rotations"]),((s["readout"],s["sign"]),),dummy
    if route=="r22_joint":
        s=joint_observable_slice(case.compiled,obs);return tuple(("R",*p,a) for p,a in s["rotations"]),s["readouts"],dummy
    if route=="operator_cone":
        return primitive_operator_cone(case.n,case.primitive,obs)["program"],tuple((p,1) for p in obs),dummy
    return None

def one(old,r23,r24,r25):
    q=family(old["family"],old["input_wires"],old["seed"]);case=Case(q,targets(q.num_qubits,old["seed"]),old["seed"],line=old["line"]);obs=case.obs
    saved=collections.defaultdict(list)
    for v in old["all_routes"]+r23["new_routes"]+r24["new_route_receipts"]+r24.get("refinement_receipts",[])+r25["new_receipts"]:append_unique(saved[tuple(v["group"])],[v])
    added=[];controls=[]
    if case.n<=12:
        selected=collections.defaultdict(set)
        for i,s in enumerate(r25["single"]):
            for m in ("cx","depth"):
                selected[(i,)].add(s[m]["chosen"]["route"])
        for j in r25["joint"].values():
            for g,r in zip(j["exact_R25"]["groups"],j["exact_R25"]["routes"]):
                if r not in CONVENTIONAL:selected[tuple(g)].add(r)
        for g,names in sorted(selected.items()):
            # Add independent conventional control for every selected group.
            for route in sorted(names|{"operator_cone"}):
                p=route_rows(case,g,route)
                if p is None:continue
                rows,rd,plan=p;chart=commuting_readout(case.n,rd)
                for style in ("star_high","star_low","tree_high"):
                    c=native_circuit(case.n,rows,style)
                    for op,*w in chart.gates:getattr(c,op.lower())(*w)
                    receipt=verify(case,g,"native_"+route+"_"+style,c,chart,plan)
                    if route=="operator_cone":controls.append(receipt);continue
                    added.append(receipt);append_unique(saved[g],[receipt])
    singles=[]
    for i,prev in enumerate(r25["single"]):
        raw=[v for v in saved[(i,)] if v["route"] not in CONVENTIONAL];s={}
        for m in ("cx","depth"):
            b=prev[m]["base"];w=min(raw,key=lambda v:plan_score(v,m));assert plan_score(w,m)<=plan_score(prev[m]["chosen"],m)
            s[m]={"base":b,"chosen":w,"outcome":outcome(w,b,m),"vs_r25":outcome(w,prev[m]["chosen"],m)}
            nctrl=[v for v in controls if v["group"]==[i]]
            if nctrl:s[m]["vs_native_control"]=outcome(w,min([b,*nctrl],key=lambda v:plan_score(v,m)),m)
        singles.append(s)
    jc={}
    for m,prev in r25["joint"].items():
        cat={mask:[v for v in saved[group_of(mask)] if v["verified"]] for mask in commuting_subsets(obs)}
        a=exact_partition(obs,cat,max_settings=prev["settings_budget"],objective=m);assert a["admitted"]
        best=a["best"];base=prev["exact_conventional"];assert plan_score(best,m)<=plan_score(prev["exact_R25"],m)
        strict=min((v for v in a["frontier"] if all(v[k]<=base[k] for k in ("cx","total_gates","max_depth","depth_sum","settings"))),key=lambda p:plan_score(p,m))
        jc[m]={"settings_budget":prev["settings_budget"],"exact_conventional":base,"exact_R26":best,"frozen_R25":prev["exact_R25"],"strict_pareto":strict,"outcome":outcome(best,base,m),"vs_r25":outcome(best,prev["exact_R25"],m)}
    return {"family":old["family"],"input_wires":old["input_wires"],"seed":old["seed"],"single":singles,"joint":jc,"new_receipts":added,"native_controls":controls}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--start",type=int,default=0);p.add_argument("--limit",type=int,default=24);a=p.parse_args()
    f=json.load(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt"));r=json.load(gzip.open(ROOT/"benchmarks/segmented_affine_r23/validation.json.gz","rt"));s=json.load(gzip.open(ROOT/"benchmarks/exact_partition_r24/validation.json.gz","rt"));t=json.load(gzip.open(ROOT/"benchmarks/rolling_frame_r25/validation.json.gz","rt"))
    rows=[]
    for i in range(a.start,min(len(f["cases"]),a.start+a.limit)):
        start=time.perf_counter();x=one(f["cases"][i],r["cases"][i],s["cases"][i],t["cases"][i]);rows.append(x);a.out.write_text(json.dumps({"cases":rows},separators=(",",":"),allow_nan=False)+"\n")
        print(i,x["family"],collections.Counter(s["cx"]["outcome"] for s in x["single"]),collections.Counter(s["depth"]["outcome"] for s in x["single"]),len(x["new_receipts"]),round(time.perf_counter()-start,2),flush=True)
