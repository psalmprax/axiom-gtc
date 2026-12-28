"""R24: exhaustive feasible commuting partitions and bounded adaptive frame cuts."""
import argparse,collections,gzip,json,math,time
from pathlib import Path
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from axiom_gtc.segmented_observable_compiler import segmented_slice,candidate_cuts
from axiom_gtc.joint_observable_compiler import commuting_readout,plan_score
from benchmark_segmented_affine_r23 import SegmentCase,outcome
from benchmark_joint_observable_r22 import family,targets,gate_program,counts

ROOT=Path(__file__).resolve().parents[1]
CONVENTIONAL={"full","wire_cone","operator_cone"}

def mask_of(group):return sum(1<<i for i in group)
def group_of(mask):return tuple(i for i in range(mask.bit_length()) if mask>>i&1)

def adaptive_cuts(case,group,limit=24,choose=2):
    """Fixed bounded search; rank previews before running native compilation."""
    ops=case.primitive;L=len(ops);old=set(candidate_cuts(ops))
    points=set(range(1,L)) if L<=limit else {round(L*i/(limit+1)) for i in range(1,limit+1)}
    points.update(L-d for d in (2,4,8,16))
    points={c for c in points if 0<c<L and c not in old}
    labels=tuple(case.obs[i] for i in group)
    preview=[]
    for cut in sorted(points):
        suffix=ops[cut:]
        # No pure-prefix/conventional route masquerading as a new slice.
        if not any(row[0]=="R" for row in suffix) or not any(row[0]!="R" for row in suffix):continue
        plan=segmented_slice(case.n,ops,labels,cut)
        qc=gate_program(case.n,plan["program"])
        chart=commuting_readout(case.n,plan["readouts"])
        for op,*w in chart.gates:getattr(qc,op.lower())(*w)
        cc=counts(qc);preview.append((cut,cc))
    chosen=set()
    for obj in ("cx","depth"):
        chosen.update(cut for cut,_ in sorted(preview,key=lambda q:(plan_score(q[1],obj),q[0]))[:choose])
    return sorted(chosen),len(preview)

def append_unique(rows,new):
    keys={(v["route"],tuple(v["group"])) for v in rows}
    for v in new:
        if v is not None and (v["route"],tuple(v["group"])) not in keys:
            rows.append(v);keys.add((v["route"],tuple(v["group"])))

def one(old,r23):
    q=family(old["family"],old["input_wires"],old["seed"])
    obs=targets(q.num_qubits,old["seed"])
    case=SegmentCase(q,obs,old["seed"],line=old["line"])
    assert [list(p) for p in obs]==old["observables"]
    cached=collections.defaultdict(list)
    for row in old["all_routes"]+r23["new_routes"]:
        append_unique(cached[tuple(row["group"])],[row])
    conventional={};advanced={};preview_count=0;added=[]
    # The 64-wire noncommuting spin case exceeded the practical external
    # MPS validation budget on novel joint groups during development.
    # Retain only its already independently verified R22/R23 catalog.
    wide_catalog_only=(old["family"]=="spin_dynamics" and case.n>32)
    # Enumerate ALL compatible subset groups (not just greedy groupings).
    for mask in commuting_subsets(obs):
        g=group_of(mask);rows=cached[g]
        if wide_catalog_only:
            conventional[mask]=[r for r in rows if r["route"] in CONVENTIONAL and r["verified"]]
            advanced[mask]=[r for r in rows if r["verified"]]
            continue
        names={r["route"] for r in rows}
        missing=[case.run(g,route) for route in sorted(CONVENTIONAL) if route not in names]
        append_unique(rows,missing);added+=missing
        names={r["route"] for r in rows}
        # Existing R23 receipts include the fixed candidate cuts in this group
        # only if it was a greedy group. Every newly enumerated group gets the
        # same fixed and block-compacted choices.
        if not any(r["route"].startswith("segment_") for r in rows):
            base=case.run(g,"r21_slice" if len(g)==1 else "r22_joint")
            new=[base]
            for cut in candidate_cuts(case.primitive):
                new.append(case.run_segment(g,cut))
            for cut in (0,*candidate_cuts(case.primitive),len(case.primitive)):
                new.append(case.run_segment(g,cut,compact=True))
            append_unique(rows,new);added += [v for v in new if v is not None]
        # Adaptive native-preview search for each SINGLE observable; for
        # joint groups retain the same frozen R23 per-group fixed search.
        if len(g)==1:
            cuts,count=adaptive_cuts(case,g);preview_count+=count
            new=[]
            for cut in cuts:
                new += [case.run_segment(g,cut),case.run_segment(g,cut,compact=True)]
            append_unique(rows,new);added += [v for v in new if v is not None]
        conventional[mask]=[r for r in rows if r["route"] in CONVENTIONAL and r["verified"]]
        advanced[mask]=[r for r in rows if r["verified"]]
    joint={}
    for objective in ("cx","depth"):
        oldj=r23["joint"][objective]
        budget=oldj["conventional"]["settings"]
        cb=exact_partition(obs,conventional,max_settings=budget,objective=objective)
        ab=exact_partition(obs,advanced,max_settings=budget,objective=objective)
        if not cb["admitted"] or not ab["admitted"]:raise AssertionError((cb,ab))
        b,a=cb["best"],ab["best"]
        # The exact advanced candidate set contains every conventional
        # candidate. A strict loss here would be an implementation error.
        assert plan_score(a,objective)<=plan_score(b,objective)
        assert plan_score(a,objective)<=plan_score(oldj["r23_matched_settings"],objective)
        metric="cx" if objective=="cx" else "max_depth"
        Pareto=[v for v in ab["frontier"] if all(v[k]<=b[k] for k in ("cx","total_gates","max_depth","depth_sum","settings"))]
        strict=min(Pareto,key=lambda p:plan_score(p,objective))
        joint[objective]={"settings_budget":budget,"exact_conventional":b,"exact_R24":a,
                          "strict_pareto":strict,"frozen_R23":oldj["r23_matched_settings"],
                          "outcome":outcome(a,b,objective),"versus_frozen_R23":outcome(a,oldj["r23_matched_settings"],objective),
                          "conventional_transitions":cb["transitions"],"advanced_transitions":ab["transitions"],
                          "conventional_frontier":len(cb["frontier"]),"advanced_frontier":len(ab["frontier"]),
                          "exact_groups":ab["verified_compatible_groups"]}
    single=[]
    for i,prev in enumerate(r23["single"]):
        g=(i,);rows=advanced[1<<i];raw=[r for r in rows if r["route"] not in CONVENTIONAL]
        # Preserve the frozen R23 raw candidate and add verified adaptive cuts;
        # never credit a conventional fallback as an independent geometry win.
        one={"observable":list(obs[i])}
        for obj in ("cx","depth"):
            best=min(raw,key=lambda v:plan_score(v,obj))
            base=prev[obj]["base"]
            one[obj]={"base":base,"chosen":best,"outcome":outcome(best,base,obj)}
        single.append(one)
    return {"family":old["family"],"input_wires":old["input_wires"],"seed":old["seed"],"line":old["line"],
            "single":single,"joint":joint,"compatible_subsets":len(conventional),
            "adaptive_cut_previews":preview_count,
            "wide_catalog_only":wide_catalog_only,
            "verified_conventional_group_count":sum(bool(v) for v in conventional.values()),
            "verified_advanced_group_count":sum(bool(v) for v in advanced.values()),
            "new_route_receipts":added,
            "catalog_counts":{str(k):{"conventional":len(conventional[k]),"advanced":len(advanced[k])} for k in conventional}}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    p.add_argument("--start",type=int,default=0);p.add_argument("--limit",type=int);p.add_argument("--skip-line",action="store_true");a=p.parse_args()
    f=json.loads(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt").read())
    r=json.loads(gzip.open(ROOT/"benchmarks/segmented_affine_r23/validation.json.gz","rt").read())
    out={"scope":"R24 exact finite catalog partition + bounded native-preview adaptive cut; same frozen inputs and setting budgets","cases":[]}
    for idx,(old,new) in enumerate(zip(f["cases"],r["cases"])):
        if idx<a.start:continue
        if a.limit is not None and idx>=a.limit:break
        st=time.perf_counter();row=one(old,new);row["elapsed"]=time.perf_counter()-st;out["cases"].append(row)
        print(idx,row["family"],row["input_wires"],"groups",row["compatible_subsets"],
              "single CX",collections.Counter(s["cx"]["outcome"] for s in row["single"]),
              "joint CX",row["joint"]["cx"]["outcome"],"vsR23",row["joint"]["cx"]["versus_frozen_R23"],
              "secs",round(row["elapsed"],2),flush=True)
        a.out.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
    if not a.skip_line:
        out["line_cases"]=[one(old,new) for old,new in zip(f["line_cases"],r["line_cases"])]
        a.out.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
