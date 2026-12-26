"""Audit large generated proof exports in independent chunks to bound Lean stack."""
import argparse,concurrent.futures,hashlib,json,tempfile
from pathlib import Path
import stem_lean_verify as v
def audit(lean,paths):
    result={"files":{}}
    with tempfile.TemporaryDirectory() as d:
        chunks=[]
        for path in paths:
            src=path.read_text().splitlines();header=src[:3];lines=src[3:]
            if not all(s.startswith("theorem ") for s in lines):raise ValueError("unexpected proof source")
            files=[]
            for i in range(0,len(lines),250):
                f=Path(d)/f"{path.stem}_{i}.lean";f.write_text("\n".join(header+lines[i:i+250])+"\n");files.append(f)
            chunks.append((path,files))
        def task(f):return v.run(lean,[f])
        for path,files in chunks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                receipts=list(pool.map(task,files))
            vals=[next(iter(r["files"].values())) for r in receipts]
            result["lean_version"]=receipts[0]["lean_version"]
            result["negative_controls"]=receipts[0]["negative_controls"]
            result["files"][str(path)]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"declarations":sum(r["declarations"] for r in vals),"axiom_free":sum(r["axiom_free"] for r in vals),"exit_code":int(any(r["exit_code"] for r in vals)),"chunks":len(vals),"chunk_size":250,"chunk_errors":[r["errors"] for r in vals if r["exit_code"]]}
            if not all(all(z["rejected"] for z in r["negative_controls"].values()) for r in receipts):raise RuntimeError("negative control failed")
            print(path,result["files"][str(path)],flush=True)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--lean",required=True);p.add_argument("--files",type=Path,nargs="+",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out=audit(a.lean,a.files);a.out.write_text(json.dumps(out,indent=2)+"\n")
    if any(v["exit_code"] or v["axiom_free"]!=v["declarations"] for v in out["files"].values()):raise SystemExit(1)
