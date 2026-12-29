"""Bounded reproducible geometry search; retain every candidate metric."""
import argparse,json,time,hashlib
from pathlib import Path
from axiom_gtc.r39_shortened_css import geometry_trial,select_rows,distance_screen,score_geometry,full_distance
from axiom_gtc.sparse_geometry_qec import css_from_rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--trials",type=int,default=1000);a=p.parse_args()
    rows=[];finalists=[]
    start=time.monotonic()
    for i in range(a.trials):
        seed=390100+i
        sx,sz,history,active=geometry_trial(seed)
        d=distance_screen(sx,sz)
        x,xc=select_rows(sx);z,zc=select_rows(sz)
        score=score_geometry(x,z,xc,zc)
        good=not any(v["witness"] for v in d)
        row={"seed":seed,"score":score,"distance_screen":d,"passed_both":good}
        rows.append(row)
        if good:finalists.append((score,seed,x,z,history,active))
        if i%100==99:
            print("trials",i+1,"distance pass",len(finalists),"best",min((x[:2] for x in finalists),default=None),"secs",round(time.monotonic()-start,1),flush=True)
    # Diverse candidates: avoid duplicate physical row sets, then take 8 best.
    chosen=[];seen=set()
    for score,seed,x,z,h,active in sorted(finalists):
        key=(x,z)
        if key in seen:continue
        seen.add(key)
        c=css_from_rows(64,x,z);d=full_distance(x,z)
        chosen.append({"seed":seed,"score":score,"x":x,"z":z,"history":h,"active_original_qubits":active,
            "k":c.k,"logical_x":c.lx,"logical_z":c.lz,"distance":d})
        if len(chosen)==8:break
    a.out.write_text(json.dumps({"trials":a.trials,"passed_both":len(finalists),"rows":rows,"finalists":chosen,
        "duration_seconds":time.monotonic()-start},separators=(",",":"))+"\n")
    print("finalists",[(r["seed"],r["score"],[(d["lower"],d["upper"]) for d in r["distance"]]) for r in chosen],flush=True)
if __name__=="__main__":main()
