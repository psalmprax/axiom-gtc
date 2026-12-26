"""Escalate only unresolved constructive theorem searches; export every proof."""
import argparse,json
from pathlib import Path
import stem_theorem_search as t
import stem_theorem_profiles as prof
def run():
    data=t.dataset();out={};proofs={"adaptive":{"heldout":[]}}
    for name,rows in (("heldout",[r[0] for r in data["test"]]),("negative",data["negative"])):
        solved=0;nodes=0;escalated=0;stages={}
        for f in rows:
            proof=None
            for cap,rank in ((128,prof.heuristic),(512,prof.heuristic),(2048,None)):
                proof,tr,n=t.search(f,cap,rank);nodes+=n
                if cap==512:escalated+=1
                if proof is not None:
                    assert t.check(f,proof);solved+=1;stages[str(cap)]=stages.get(str(cap),0)+1
                    if name=="heldout":proofs["adaptive"]["heldout"].append((f,proof))
                    break
        out[name]={"cases":len(rows),"proved":solved,"nodes":nodes,"escalated":escalated,"solved_by_cap":stages}
    return out,proofs
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--lean-out",type=Path,required=True);a=p.parse_args()
    out,proofs=run();r={"scope":"Adaptive deterministic proof-search resource policy. Only unresolved statements escalate, no model accuracy credit. Exact typed terms independently exported to Lean; 64 negative controls include nonconstructive statements." ,"results":out,"lean_theorems_exported":t.export_lean(proofs,a.lean_out)}
    a.out.write_text(json.dumps(r,indent=2)+"\n")
