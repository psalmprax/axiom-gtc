"""Counterexample-guided avoidance of actual distinct-location hook witnesses."""
import argparse,json,re,hashlib,time
from pathlib import Path
from itertools import product
from axiom_gtc.r39_crossing_schedule import hook_constraints,synthesize_coloring,physical_coloring,pack_coloring,unpack_coloring
from axiom_gtc.r38_steady_memory import export_steady_memory
from audit_r38_steady_distance import census
from benchmark_r38_codesign import profile

def witnesses(circuit):
    where=census(circuit);keys=sorted(where);seen={0:(0,())}
    conflicts=0;bad=[];unique=set()
    def add(d,v,path):
        nonlocal conflicts
        old=seen.get(d)
        if old is None:seen[d]=(v,path);return
        if old[0]==v:return
        conflicts+=1;ids=tuple(sorted(set(old[1])^set(path)))
        if not ids or ids in unique:return
        unique.add(ids)
        for places in product(*(where[keys[i]] for i in ids)):
            if len(set(places))!=len(places):continue
            bad.append({"signatures":[keys[i] for i in ids],"locations":places,
                        "physical_alternatives":[where[keys[i]][p] for i,p in zip(ids,places)]})
            break
    for i,(d,v) in enumerate(keys):add(d,v,(i,))
    pairs=0
    for i,(d,v) in enumerate(keys):
        for j in range(i+1,len(keys)):
            dd,vv=keys[j];add(d^dd,v^vv,(i,j));pairs+=1
    return {"lower":5 if not conflicts else None,"conflicts":conflicts,"witnesses":bad,"pairs":pairs,"signatures":len(keys)}

def make_cut(witness,axis,slots,x,z):
    result=set()
    for fault in witness["physical_alternatives"]:
        m=re.search(r"resolving to DEPOLARIZE2\([^)]*\) (\d+) (\d+)",fault)
        if not m:continue
        wires=[int(v) for v in m.groups()]
        if sum(q>=64 for q in wires)!=1:continue
        a=next(q for q in wires if q>=64);q=next(q for q in wires if q<64)
        # physical_coloring allocates Z checks first, then X.
        basis="Z" if a<64+len(z) else "X"
        if basis!=axis:continue
        i=a-64 if basis=="Z" else a-64-len(z)
        line=fault.split("flipped_pauli_product: ",1)
        if len(line)!=2:continue
        pauli=line[1].splitlines()[0]
        if not (re.search(rf"\b[{axis}Y]{a}\b",pauli)):continue
        for aa,ii,r in slots:
            if aa==basis and ii==i and r!=q:
                result.add((basis,i,q,r,slots[basis,i,q]<slots[basis,i,r]))
    return tuple(sorted(result))

def main():
    p=argparse.ArgumentParser();p.add_argument("--geometry",type=Path,required=True);p.add_argument("--hook",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    g=json.loads(a.geometry.read_text())["finalists"][0];x,z=tuple(g["x"]),tuple(g["z"]);hooks=hook_constraints(x,z)
    prior=next(r for r in json.loads(a.hook.read_text()) if r["geometry_index"]==0 and r["solver"]["depth"]==9 and "slots" in r)
    slots=unpack_coloring(prior["slots"]);depth=9;cuts=set();rows=[]
    for i in range(12):
        s,cert=physical_coloring(x,z,slots,depth);row={"iteration":i,"geometry_index":0,"geometry_seed":g["seed"],"slots":pack_coloring(slots),
            "certificate":cert,"solver":{"depth":depth},"physical_resources":s.counts,"distance":{},"total_wires":s.max_wire}
        new=set()
        for axis in ("X","Z"):
            c,stats=export_steady_memory(s,axis,3,profile(.005))
            v=witnesses(c.circuit);row["distance"][axis]={"circuit_sha256":hashlib.sha256(str(c.circuit).encode()).hexdigest(),**v}
            row["steady_resources"]=stats
            new.update(cut for w in v["witnesses"] if (cut:=make_cut(w,axis,slots,x,z)))
        row["new_cuts"]=len(new-cuts);cuts.update(new);row["total_cuts"]=len(cuts);rows.append(row)
        a.out.write_text(json.dumps(rows,separators=(",",":"))+"\n")
        print("iteration",i,"conflicts",[(k,v["conflicts"]) for k,v in row["distance"].items()],"new cuts",row["new_cuts"],"total",len(cuts),flush=True)
        if all(v["lower"]==5 for v in row["distance"].values()) or not row["new_cuts"]:break
        other,receipt=synthesize_coloring(x,z,depth,seed=391400+i,limit=2.,hooks=hooks,cuts=tuple(sorted(cuts)),hint=slots)
        row["next_solver"]=receipt
        a.out.write_text(json.dumps(rows,separators=(",",":"))+"\n")
        if other is None:print("bounded solver",receipt["status"],flush=True);break
        slots=other
if __name__=="__main__":main()
