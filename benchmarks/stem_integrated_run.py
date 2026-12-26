"""One opt-in entry point for combined geometry, quantum routing, memory and verification.

The evaluated planner, proof ranker and finite-library discovery controller
remain specialized modules; no claim that one neural net learned all tasks.
"""
import argparse,json,hashlib,time
from pathlib import Path
import torch
import stem_integrated_discovery as discovery
import stem_integrated_proof_benchmark as proof
import stem_workflow_evolution as workflow
import stem_workflow_asgm as asgm
ROOT=Path(__file__).resolve().parents[1]
def main(work,out):
    work.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    ck=ROOT/"benchmarks/data/stem-geometric-adaptive-checkpoints"
    configs={p.stem:{"checkpoint":str(p.with_suffix(".npz")),"config":json.loads(p.read_text())} for p in sorted(ck.glob("*.json"))}
    if set(configs)!={"dense_continued_classical","dense_continued_hybrid","geometry_adaptive_hybrid","geometry_classical","geometry_fixed_hybrid"}:raise RuntimeError("expected frozen model comparison set")
    reports={}
    for name,run in (
        ("discovery",lambda:discovery.integrated(work/"plans",configs)),
        ("proof",lambda:proof.run(work/"proofs",out/"integrated-proofs.lean")),
        ("workflow",lambda:workflow.run(work/"workflow",out/"workflow-proofs.lean")),
        ("asgm",lambda:asgm.run(work/"asgm",out/"asgm-proofs.lean"))):
        start=time.perf_counter();res=run();p=out/f"{name}.json";p.write_text(json.dumps(res,indent=2)+"\n")
        reports[name]={"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"seconds":time.perf_counter()-start}
    (out/"run-manifest.json").write_text(json.dumps({"scope":"all four verified integrated routes; existing model defaults unchanged; no autonomous code edits","reports":reports},indent=2)+"\n")
    return reports
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--work",required=True,type=Path);p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);print(json.dumps(main(a.work,a.out),indent=2))
