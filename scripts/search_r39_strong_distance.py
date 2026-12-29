"""Revisit every frozen distance-qualified seed; retain all exact d<=6 audits."""
import json,argparse,time
from pathlib import Path
from axiom_gtc.r39_shortened_css import geometry_trial,select_rows,full_distance,score_geometry
from axiom_gtc.sparse_geometry_qec import css_from_rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--geometry",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    base=json.loads(a.geometry.read_text());rows=[];selected=[];start=time.monotonic()
    for i,r in enumerate(q for q in base["rows"] if q["passed_both"]):
        seed=r["seed"];sx,sz,history,active=geometry_trial(seed);x,xc=select_rows(sx);z,zc=select_rows(sz);d=full_distance(x,z)
        score=score_geometry(x,z,xc,zc)
        rows.append({"seed":seed,"score":score,"distance":d})
        if min(d[0]["lower"],d[1]["lower"])>=6:
            c=css_from_rows(64,x,z)
            selected.append({"seed":seed,"score":score,"x":x,"z":z,"history":history,"active_original_qubits":active,
                "k":c.k,"logical_x":c.lx,"logical_z":c.lz,"distance":d})
        if i%50==49:print("audited",i+1,"strong",len(selected),"secs",round(time.monotonic()-start,1),flush=True)
    selected.sort(key=lambda q:(q["score"],q["seed"]))
    a.out.write_text(json.dumps({"rows":rows,"strong_count":len(selected),"finalists":selected[:4],"duration_seconds":time.monotonic()-start},separators=(",",":"))+"\n")
    print("strong candidates",[(r["seed"],r["score"],[(d["lower"],d["upper"]) for d in r["distance"]]) for r in selected[:4]],flush=True)
if __name__=="__main__":main()
