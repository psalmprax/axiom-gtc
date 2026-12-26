"""Audit independent group proof declarations in small parallel Lean files."""
import argparse,concurrent.futures,hashlib,json,re,subprocess,tempfile,time
from pathlib import Path
from stem_lean_verify import run
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--lean",default="lean");p.add_argument("--group",type=Path,required=True);p.add_argument("--bridges",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    src=a.group.read_text().splitlines();header=[x for x in src if x.startswith("set_option")];decl=[x for x in src if x.startswith("theorem ")]
    if not decl or len(header)+len(decl)!=len(src):raise ValueError("unexpected source lines")
    start=time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);files=[]
        for i in range(0,len(decl),8):
            f=root/f"Group{i}.lean";lines=decl[i:i+8];names=[re.match(r"theorem ([A-Za-z0-9_]+)",x)[1] for x in lines]
            f.write_text("\n".join(header+lines+[f"#print axioms {n}" for n in names])+"\n");files.append((f,len(lines)))
        def check(item):
            f,n=item;r=subprocess.run([a.lean,str(f)],capture_output=True,text=True,timeout=240)
            return {"declarations":n,"axiom_free":r.stdout.count("does not depend on any axioms"),"exit_code":r.returncode,"errors":r.stderr[:300]+(r.stdout[:300] if r.returncode else "")}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:checks=list(ex.map(check,files))
    bridges=run(a.lean,[a.bridges])
    result={"group_source_sha256":hashlib.sha256(a.group.read_bytes()).hexdigest(),"group_declarations":len(decl),"group_axiom_free":sum(x["axiom_free"] for x in checks),"group_all_exit_zero":all(not x["exit_code"] for x in checks),"groups":checks,"seconds":time.perf_counter()-start,"bridges":bridges}
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    if not result["group_all_exit_zero"] or result["group_axiom_free"]!=len(decl) or any(v["exit_code"] or v["axiom_free"]!=v["declarations"] for v in bridges["files"].values()):raise SystemExit(1)
