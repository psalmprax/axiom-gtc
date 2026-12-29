"""Consolidate exact packed matrices and physical trajectory records.

The ZIP is deterministic over member bytes; its manifest links all
members to generated receipts and verifies exact shapes/counts.
"""
import argparse,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
from axiom_gtc.d23_symplectic_fault_matrix import gf2_rank
def sha(x):return hashlib.sha256(x).hexdigest()
def build(folder):
    files=sorted(folder.glob("matrix-*.npz"))+sorted(folder.glob("cycles-*.npz"))
    if len(files)!=36:raise ValueError("expected 24 matrices and 12 cycle records")
    manifest={"members":[{"file":f.name,"bytes":f.stat().st_size,"sha256":sha(f.read_bytes())} for f in files]}
    p=folder/"direction23-binary-evidence.zip"
    with zipfile.ZipFile(p,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for f in files:
            zi=zipfile.ZipInfo(f.name,(1980,1,1,0,0,0));zi.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(zi,f.read_bytes())
        zi=zipfile.ZipInfo("manifest.json",(1980,1,1,0,0,0));zi.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(zi,json.dumps(manifest,separators=(",",":"),sort_keys=True).encode())
    return p
def verify(folder):
    p=folder/"direction23-binary-evidence.zip";rows=json.loads((folder/"symplectic-summary.json").read_text())
    cycles=json.loads((folder/"single-shot-summary.json").read_text())
    with zipfile.ZipFile(p) as z:
        if z.testzip() is not None:raise ArithmeticError("ZIP corruption")
        manifest=json.loads(z.read("manifest.json"));members={r["file"]:r for r in manifest["members"]}
        if len(members)!=36 or set(z.namelist())!=set(members)|{"manifest.json"}:raise ValueError("members")
        for r in members.values():
            data=z.read(r["file"])
            if len(data)!=r["bytes"] or sha(data)!=r["sha256"]:raise ArithmeticError("member hash")
        for row in rows:
            name=row["matrix_file"];data=z.read(name)
            if sha(data)!=row["matrix_sha256"]:raise ArithmeticError("matrix receipt hash")
            q=np.load(io.BytesIO(data),allow_pickle=False);h=q["H"];l=q["L"];loc=q["location"]
            if len(h)!=row["physical_alternatives"] or len(q["basis_H"])!=row["coordinate_columns"] or loc.shape!=(len(h),3):raise ArithmeticError("matrix shape")
            vals=[sum(int(x)<<(64*j) for j,x in enumerate(v)) for v in h]
            if gf2_rank(vals)!=row["rank_H"] or gf2_rank(d|(int(o)<<row["nd"]) for d,o in zip(vals,l))!=row["rank_HL"]:raise ArithmeticError("matrix rank")
            pairs={(d,int(o),tuple(map(int,where))) for d,o,where in zip(vals,l,loc) if d or o}
            if len(pairs)!=row["signature_location_pairs"]:raise ArithmeticError("matrix signature-location count")
        for row in cycles:
            a=np.load(io.BytesIO(z.read(row["sample_file"])),allow_pickle=False)["records"]
            if a.shape!=(row["shots"],4,5):raise ArithmeticError("trajectory shape")
            for c in row["counts"]:
                r=a[:,c["cycle"]-1,:];valid=r[:,0].astype(bool)
                if (int((~valid).sum()),int(r[:,1].sum()),int((r[:,2]>0).sum()),int((r[:,3]>0).sum()))!=(c["unresolved"],c["confirmed_logical"],c["residual_nonzero"],c["any_decoder_abstain"]):raise ArithmeticError("trajectory receipt")
    receipt={"archive":p.name,"sha256":sha(p.read_bytes()),"bytes":p.stat().st_size,"verified_members":len(members),
        "matrix_rows":len(rows),"trajectory_rows":len(cycles),"trajectory_shots":sum(r["shots"] for r in cycles),"members":manifest["members"]}
    (folder/"binary-archive-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("verified",len(members),"members",receipt["bytes"],receipt["sha256"])
def main():
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);a.add_argument("--verify-only",action="store_true");p=a.parse_args()
    if not p.verify_only:build(p.out)
    verify(p.out)
if __name__=="__main__":main()
