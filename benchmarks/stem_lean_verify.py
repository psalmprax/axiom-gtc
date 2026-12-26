"""Independently verify generated Lean source and audit axioms/negative controls."""
import argparse,hashlib,json,re,subprocess,tempfile,time
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run(lean,paths):
    version=subprocess.check_output([lean,"--version"],text=True).strip()
    out={"lean_version":version,"files":{}}
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        for path in paths:
            src=path.read_text();names=re.findall(r"^theorem ([A-Za-z0-9_]+)",src,re.M)
            if not names or re.search(r"\b(sorry|admit|axiom|unsafe)\b",src):raise ValueError("unapproved declaration in proof export")
            # All theorem declarations are checked; inspect axioms of every theorem.
            audit=d/"Audit.lean";audit.write_text(src+"\n"+"\n".join(f"#print axioms {n}" for n in names)+"\n")
            start=time.perf_counter();r=subprocess.run([lean,str(audit)],capture_output=True,text=True,timeout=240)
            count=r.stdout.count("does not depend on any axioms")
            out["files"][str(path)]={"sha256":sha(path),"declarations":len(names),"exit_code":r.returncode,"axiom_free":count,"seconds":time.perf_counter()-start,"errors":r.stderr[:500]+("\n"+r.stdout[:500] if r.returncode else "")}
        controls={}
        for name,src in (("bad_proof","set_option linter.unusedVariables false\nset_option warningAsError true\ntheorem invalid (P Q : Prop) : P → Q := fun h => h\n"),("sorry","set_option warningAsError true\ntheorem invalid (P : Prop) : P := by sorry\n")):
            f=d/"Negative.lean";f.write_text(src);r=subprocess.run([lean,str(f)],capture_output=True,text=True,timeout=30)
            controls[name]={"exit_code":r.returncode,"rejected":r.returncode!=0,"diagnostic":r.stdout[:400]+r.stderr[:400]}
        out["negative_controls"]=controls
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--lean",default="lean");p.add_argument("--files",type=Path,nargs="+",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out=run(a.lean,a.files);a.out.write_text(json.dumps(out,indent=2)+"\n")
    if any(v["exit_code"] or v["axiom_free"]!=v["declarations"] for v in out["files"].values()) or not all(v["rejected"] for v in out["negative_controls"].values()):raise SystemExit(1)
