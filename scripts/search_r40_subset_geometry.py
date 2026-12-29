"""Physical fault floor *before* selecting candidates for noisy development."""
import argparse,json,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from benchmark_correlated_detector_r18 import setup_arm
from benchmark_r38_codesign import physical
from benchmark_r39_noise import PROFILES
from axiom_gtc.r39_physical_memory import export_r39_memory
from axiom_gtc.r40_subset_geometry import candidates,physical_subset
from audit_r38_steady_distance import audit

def expanded_correlation(circuit):
    """Single-fault support expansion. No probability result is inferred.

    The mutually exclusive channels have identical single-event signatures
    after replacing ELSE by independent E. Absence of collision on this
    enlarged set proves the lower bound. A witness involving two alternatives
    at the same original correlated-pair location would not prove a real
    fault; conservatively refuse lower bound on any collision.
    """
    import stim
    out=stim.Circuit()
    for ins in circuit.flattened():
        if ins.name=="ELSE_CORRELATED_ERROR":
            out.append("CORRELATED_ERROR",ins.targets_copy(),ins.gate_args_copy())
        else:out.append(ins)
    return out

def make_arm(spec):
    full,_=setup_arm(f"parallel-shear8-64-full-cross{spec['order']}",0)
    return physical_subset(full,spec["slots"])

def one(job):
    spec,path=job
    s,cert=make_arm(spec)
    row={"spec":spec,"certificate":cert,"total_wires":s.max_wire,"counts":s.counts,"audits":{}}
    # Audit every axis even if one fails; only correlated audit for
    # architectures passing both uniform independent-noise axes.
    for pi,p in enumerate(PROFILES):
        if pi and not row["uniform_qualified"]:break
        for axis in ("X","Z"):
            obj,stats=export_r39_memory(s,axis,3,p)
            circ=obj.circuit
            ac=expanded_correlation(circ) if pi else circ
            r=audit(ac)
            if pi and r["witness"] is not None:
                # The enlarged-collision witness may combine mutually
                # exclusive alternatives; do not claim physical compatibility.
                r["upper_expanded"]=r.pop("upper");r["expanded_witness"]=r.pop("witness")
            row["audits"][f"{pi}-{axis}"]={"circuit_sha256":hashlib.sha256(str(circ).encode()).hexdigest(),
                "audit_circuit_sha256":hashlib.sha256(str(ac).encode()).hexdigest(),**r}
            row[f"resources_{pi}"]=stats
        row["uniform_qualified" if pi==0 else "correlated_qualified"]=all(row["audits"][f"{pi}-{a}"]["lower"]==5 for a in ("X","Z"))
    row.setdefault("correlated_qualified",False)
    path.write_text(json.dumps(row,separators=(",",":"))+"\n")
    print(spec["keep"],spec["index"],spec["order"],row["uniform_qualified"],row["correlated_qualified"],flush=True)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    full,_=setup_arm("parallel-shear8-64-full-cross2",0);specs=[];geometry=[]
    for keep in (26,27,28,29):
        x=candidates(full,"X",keep,400100+keep*2);z=candidates(full,"Z",keep,400101+keep*2)
        geometry.append({"keep":keep,"X":x,"Z":z})
        for i,(xx,zz) in enumerate(zip(x["selected"],z["selected"])):
            for order in range(4):specs.append({"keep":keep,"index":i,"order":order,"slots":sorted((*xx["slots"],*zz["slots"]))})
    (a.out/"geometry-candidates.json").write_text(json.dumps(geometry,indent=2)+"\n")
    jobs=[(s,a.out/f"fault-{s['keep']}-{s['index']}-{s['order']}.json") for s in specs]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(one,[j for j in jobs if not j[1].exists()]))
    rows=[json.loads(path.read_text()) for _,path in jobs]
    qualified=[r for r in rows if r["uniform_qualified"] and r["correlated_qualified"]]
    qualified.sort(key=lambda r:(r["total_wires"],r["resources_0"]["idle"],r["spec"]["keep"],r["spec"]["index"],r["spec"]["order"]))
    selected=qualified[:6]
    (a.out/"geometry-summary.json").write_text(json.dumps({"attempts":len(rows),
        "uniform_qualified":sum(r["uniform_qualified"] for r in rows),"both_profiles_qualified":len(qualified),
        "selected":[r["spec"] for r in selected],
        "all_qualification":[{"spec":r["spec"],"uniform":r["uniform_qualified"],"correlated":r["correlated_qualified"]} for r in rows]},indent=2)+"\n")
if __name__=="__main__":main()
