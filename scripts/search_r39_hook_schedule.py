"""Code-derived hook-aware crossing schedule search, independent audit."""
import argparse,json,hashlib
from pathlib import Path
from axiom_gtc.r39_crossing_schedule import hook_constraints,synthesize_coloring,physical_coloring,pack_coloring
from axiom_gtc.r38_steady_memory import export_steady_memory
from audit_r38_steady_distance import audit
from benchmark_r38_codesign import profile

def main():
    p=argparse.ArgumentParser();p.add_argument("--geometry",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    geo=json.loads(a.geometry.read_text())["finalists"];rows=[]
    for j,g in enumerate(geo[:3]):
        x,z=tuple(g["x"]),tuple(g["z"]);degree=g["score"][0];hc=hook_constraints(x,z)
        print("geometry",j,"hook constraints",len(hc),flush=True)
        for depth in range(degree,degree+4):
            seed=391300+10*j+depth-degree
            slots,sr=synthesize_coloring(x,z,depth,seed=seed,limit=2.,hooks=hc)
            row={"geometry_index":j,"geometry_seed":g["seed"],"solver":sr}
            if slots is None:
                rows.append(row);a.out.write_text(json.dumps(rows,indent=2)+"\n")
                print(j,depth,sr["status"],round(sr.get("wall_seconds",0),1),flush=True);continue
            s,cert=physical_coloring(x,z,slots,depth);row.update({"slots":pack_coloring(slots),"certificate":cert,
                "physical_resources":s.counts,"total_wires":s.max_wire,"extraction_ticks":len(s.ticks),"distance":{}})
            for axis in ("X","Z"):
                obj,stats=export_steady_memory(s,axis,3,profile(.005))
                c=obj.circuit;audit_result=audit(c)
                row["distance"][axis]={"circuit_sha256":hashlib.sha256(str(c).encode()).hexdigest(),**audit_result}
                row["steady_resources"]=stats
            rows.append(row);a.out.write_text(json.dumps(rows,indent=2)+"\n")
            admitted=all(v["lower"] is not None and v["lower"]>=5 for v in row["distance"].values())
            print("hook candidate",j,depth,[(a,v["lower"],v["upper"],v["total_conflicts"]) for a,v in row["distance"].items()],"admitted",admitted,flush=True)
            if admitted:break
        else:continue
    a.out.write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
