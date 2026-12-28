"""Refine nonwinning R24 slices around their structural frame boundaries."""
import argparse,gzip,json,collections,time
from pathlib import Path
from axiom_gtc.segmented_observable_compiler import segmented_slice
from axiom_gtc.joint_observable_compiler import commuting_readout,plan_score
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from benchmark_segmented_affine_r23 import SegmentCase,outcome
from benchmark_joint_observable_r22 import family,targets,gate_program,counts
from benchmark_exact_partition_r24 import CONVENTIONAL,append_unique,group_of

ROOT=Path(__file__).resolve().parents[1]
def refine_case(old,r23,r24):
    q=family(old["family"],old["input_wires"],old["seed"])
    obs=targets(q.num_qubits,old["seed"])
    case=SegmentCase(q,obs,old["seed"],line=old["line"])
    L=len(case.primitive)
    cached=collections.defaultdict(list)
    for r in old["all_routes"]+r23["new_routes"]+r24["new_route_receipts"]:
        append_unique(cached[tuple(r["group"])],[r])
    receipts=[];previewed=0
    for i,prev in enumerate(r24["single"]):
        if q.num_qubits>12:continue
        if all(prev[obj]["outcome"]=="win" or prev[obj]["base"]["cx" if obj=="cx" else "max_depth"]==0 for obj in ("cx","depth")):continue
        g=(i,);labels=(obs[i],)
        used={r.get("cut") for r in cached[g] if "cut" in r}
        centers={prev[obj]["chosen"].get("cut",0) for obj in ("cx","depth")}
        cuts={c+d for c in centers for d in (-8,-4,-2,-1,1,2,4,8)}
        cuts.update(L-d for d in (1,2,3,4,5,6,8,10,12,16,24))
        cuts={c for c in cuts if 0<c<L and c not in used}
        previews=[]
        for cut in sorted(cuts):
            # Terminal Clifford-only blocks can be absorbed in readout.
            # A pure rotation suffix with no chart change is not a
            # second-pass geometry candidate.
            if not any(row[0]!="R" for row in case.primitive[cut:]):continue
            plan=segmented_slice(case.n,case.primitive,labels,cut)
            x=gate_program(case.n,plan["program"])
            chart=commuting_readout(case.n,plan["readouts"])
            for op,*w in chart.gates:getattr(x,op.lower())(*w)
            previews.append((cut,counts(x)))
        previewed+=len(previews)
        chosen=set()
        for obj in ("cx","depth"):
            chosen.update(c for c,_ in sorted(previews,key=lambda a:(plan_score(a[1],obj),a[0]))[:2])
        for cut in sorted(chosen):
            for compact in (False,True):
                ret=case.run_segment(g,cut,compact)
                if ret is not None:
                    receipts.append(ret);append_unique(cached[g],[ret])
    singles=[]
    for i,prev in enumerate(r24["single"]):
        variants=[v for v in cached[(i,)] if v["route"] not in CONVENTIONAL]
        row={"observable":list(obs[i])}
        for obj in ("cx","depth"):
            best=min(variants,key=lambda v:plan_score(v,obj));base=prev[obj]["base"]
            row[obj]={"base":base,"chosen":best,"outcome":outcome(best,base,obj)}
        singles.append(row)
    joint={}
    conventional={mask:[v for v in cached[group_of(mask)] if v["route"] in CONVENTIONAL and v["verified"]] for mask in commuting_subsets(obs)}
    advanced={mask:[v for v in cached[group_of(mask)] if v["verified"]] for mask in commuting_subsets(obs)}
    for obj,oldj in r24["joint"].items():
        budget=oldj["settings_budget"]
        cr=exact_partition(obs,conventional,max_settings=budget,objective=obj)
        ar=exact_partition(obs,advanced,max_settings=budget,objective=obj)
        assert cr["admitted"] and ar["admitted"]
        a,b=ar["best"],cr["best"]
        assert plan_score(a,obj)<=plan_score(oldj["exact_R24"],obj)
        assert plan_score(b,obj)==plan_score(oldj["exact_conventional"],obj)
        strict=min((v for v in ar["frontier"] if all(v[k]<=b[k] for k in ("cx","total_gates","max_depth","depth_sum","settings"))),key=lambda p:plan_score(p,obj))
        joint[obj]={**oldj,"exact_R24":a,"strict_pareto":strict,"outcome":outcome(a,b,obj),
                    "versus_frozen_R23":outcome(a,oldj["frozen_R23"],obj),"second_pass":outcome(a,oldj["exact_R24"],obj),
                    "advanced_transitions":ar["transitions"],"advanced_frontier":len(ar["frontier"])}
    return {**r24,"single":singles,"joint":joint,"refinement_previews":previewed,
            "refinement_receipts":receipts}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--start",type=int,default=0);p.add_argument("--limit",type=int);a=p.parse_args()
    f=json.loads(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt").read())
    r=json.loads(gzip.open(ROOT/"benchmarks/segmented_affine_r23/validation.json.gz","rt").read())
    s=json.loads(a.input.read_text());out={"cases":[]}
    # input may contain a slice of the panel; align stable key.
    lookup={(c["family"],c["input_wires"],c["seed"]):(c,v) for c,v in zip(f["cases"],r["cases"])}
    for i,c in enumerate(s["cases"]):
        if i<a.start:continue
        if a.limit is not None and i>=a.limit:break
        old,r23=lookup[(c["family"],c["input_wires"],c["seed"])]
        row=refine_case(old,r23,c);out["cases"].append(row)
        print(c["family"],c["input_wires"],"CX",collections.Counter(v["cx"]["outcome"] for v in row["single"]),"new receipts",len(row["refinement_receipts"]),flush=True)
        a.out.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
