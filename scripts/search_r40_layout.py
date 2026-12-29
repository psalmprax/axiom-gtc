"""Finite permutation search for explicit grid-correlated fault constraints."""
import argparse,json,hashlib
from random import Random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from benchmark_r38_codesign import physical
from benchmark_r39_noise import PROFILES
from axiom_gtc.r39_physical_memory import export_r39_memory
from axiom_gtc.r40_subset_geometry import permute_data
from search_r40_subset_geometry import make_arm,expanded_correlation
from audit_r38_steady_distance import audit

def grouped_locations(original,expanded,witness):
    """Map all same-pair ELSE alternatives back to one actual location."""
    ii=list(original.flattened());jj=list(expanded.flattened())
    if len(ii)!=len(jj):return None
    groups={};start=None
    for i,(a,b) in enumerate(zip(ii,jj)):
        if a.name=="ELSE_CORRELATED_ERROR":
            if start is None or b.name not in ("E","CORRELATED_ERROR"):return None
            groups[i]=start
        else:
            start=i if a.name in ("E","CORRELATED_ERROR") else None
            groups[i]=i
    places=[]
    for i,u,v in witness["locations"]:
        if i not in groups:return None
        places.append((groups[i],u,v))
    return places if len(set(places))==len(places) else None

def one(job):
    spec,i,path=job
    s,_=make_arm(spec) if spec else physical("R38-cross2-60checks-fused")[:2]
    p=list(range(64));Random(400900+i).shuffle(p);s,cert=permute_data(s,p)
    row={"base_spec":spec,"index":i,"seed":400900+i,"permutation":p,"certificate":cert,"total_wires":s.max_wire,"audits":{}}
    for axis in ("X","Z"):
        obj,stats=export_r39_memory(s,axis,3,PROFILES[1]);c=obj.circuit;x=expanded_correlation(c)
        r=audit(x)
        if r["witness"] is not None:
            places=grouped_locations(c,x,r["witness"])
            r["actual_distinct_location_groups"]=places
            if places is None:r["expanded_upper"]=r.pop("upper")
        row["audits"][axis]={"circuit_sha256":hashlib.sha256(str(c).encode()).hexdigest(),**r}
        row["resources"]=stats
    row["correlated_qualified"]=all(r["lower"]==5 for r in row["audits"].values())
    if row["correlated_qualified"]:
        row["uniform_audit"]={}
        for axis in ("X","Z"):
            obj,_=export_r39_memory(s,axis,3,PROFILES[0]);r=audit(obj.circuit);row["uniform_audit"][axis]=r
        row["uniform_qualified"]=all(r["lower"]==5 for r in row["uniform_audit"].values())
    else:row["uniform_qualified"]=False
    path.write_text(json.dumps(row,separators=(",",":"))+"\n")
    print("layout",i,s.max_wire,row["correlated_qualified"],row["uniform_qualified"],[(k,v["total_conflicts"]) for k,v in row["audits"].items()],flush=True)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=3);p.add_argument("--baseline",action="store_true");a=p.parse_args()
    # Existing rows may be available before all physical candidates finish.
    rows=[json.loads(path.read_text()) for path in a.out.glob("fault-*-*-*.json")]
    valid=sorted((r for r in rows if r["uniform_qualified"]),key=lambda r:(r["total_wires"],r["spec"]["index"],r["spec"]["order"]))
    if not valid and not a.baseline:raise ValueError("no uniform candidate yet")
    spec=None if a.baseline else valid[0]["spec"]
    name="baseline" if a.baseline else "short"
    jobs=[(spec,i,a.out/f"layout-{name}-{i}.json") for i in range(24)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(one,[j for j in jobs if not j[2].exists()]))
    rows=[json.loads(path.read_text()) for _,_,path in jobs]
    qualified=[r for r in rows if r["uniform_qualified"] and r["correlated_qualified"]]
    (a.out/f"layout-{name}-summary.json").write_text(json.dumps({"attempts":len(rows),"qualified":len(qualified),
        "selected":[{"base_spec":r["base_spec"],"permutation":r["permutation"],"index":r["index"],"total_wires":r["total_wires"]} for r in qualified]},indent=2)+"\n")
if __name__=="__main__":main()
