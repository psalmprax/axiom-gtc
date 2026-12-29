"""Bounded CP-SAT geometry schedule search and physical fault-distance audit."""
import argparse,json,time,hashlib
from pathlib import Path
from axiom_gtc.r39_crossing_schedule import synthesize_coloring,physical_coloring,pack_coloring
from axiom_gtc.r38_steady_memory import export_steady_memory
from audit_r38_steady_distance import audit
from benchmark_r38_codesign import profile

def main():
    p=argparse.ArgumentParser();p.add_argument("--geometry",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--start",type=int,default=0);p.add_argument("--stop",type=int,default=8);a=p.parse_args()
    geo=json.loads(a.geometry.read_text())["finalists"];rows=[]
    for j in range(a.start,min(len(geo),a.stop)):
        g=geo[j];x,z=tuple(g["x"]),tuple(g["z"]);degree=g["score"][0]
        # At most three layers beyond degree. Search each bound once, then
        # two independent schedules at first feasible depth if FT floor fails.
        found=None
        for depth in range(degree,degree+4):
            seed=391100+10*j+depth-degree
            slots,sr=synthesize_coloring(x,z,depth,seed=seed,limit=2.0)
            row={"geometry_seed":g["seed"],"geometry_index":j,"solver":sr}
            if slots is None:
                rows.append(row);a.out.write_text(json.dumps(rows,indent=2)+"\n")
                print(j,depth,sr["status"],round(sr.get("wall_seconds",0),1),flush=True);continue
            found=depth
            for alt in range(3):
                if alt:
                    slots,sr=synthesize_coloring(x,z,depth,seed=391200+10*j+alt,limit=2.0)
                    row={"geometry_seed":g["seed"],"geometry_index":j,"solver":sr}
                    if slots is None:rows.append(row);continue
                try:s,cert=physical_coloring(x,z,slots,depth)
                except (ValueError,ArithmeticError) as err:
                    row["physical_refusal"]=str(err);rows.append(row);continue
                row.update({"slots":pack_coloring(slots),"certificate":cert,"physical_resources":s.counts,
                    "total_wires":s.max_wire,"extraction_ticks":len(s.ticks),"distance":{}})
                for axis in ("X","Z"):
                    obj,stats=export_steady_memory(s,axis,3,profile(.005))
                    c=obj.circuit;audit_result=audit(c)
                    row["distance"][axis]={"circuit_sha256":hashlib.sha256(str(c).encode()).hexdigest(),**audit_result}
                    row["steady_resources"]=stats
                rows.append(row)
                admitted=all(v["lower"] is not None and v["lower"]>=5 for v in row["distance"].values())
                print("candidate",j,depth,alt,"fault bounds",[(k,v["lower"],v["upper"]) for k,v in row["distance"].items()],"admitted",admitted,flush=True)
                a.out.write_text(json.dumps(rows,indent=2)+"\n")
                if admitted:break
            break
    a.out.write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
