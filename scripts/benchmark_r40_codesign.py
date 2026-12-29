"""Fresh matched physical decoder and architecture evaluation."""
import argparse,json,hashlib,time,importlib.metadata
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import binomtest,fisher_exact
from benchmark_r38_codesign import physical,IBMF
from benchmark_r39_noise import PROFILES
from benchmark_independent_qec import tesseract_predict,hash_array,outcome
from benchmark_tesseract_reference import interval
from axiom_gtc.independent_stim_memory import split_projection
from axiom_gtc.r39_physical_memory import export_r39_memory
from axiom_gtc.r39_joint_recovery import ConditionalRecovery
from axiom_gtc.r40_fault_recovery import FaultAwareRecovery
from axiom_gtc.r40_subset_geometry import permute_data
from search_r40_subset_geometry import make_arm

ARMS=("R40-116-layout0","R38-cross2-60checks-fused",IBMF)
MODES=("split","r39-conditional","r40-conditional-path","r40-tempered-path")

def arm_schedule(arm,folder):
    if arm not in ARMS:raise ValueError("arm")
    if arm!=ARMS[0]:return physical(arm)[0]
    row=json.loads((folder/"layout-short-0.json").read_text())
    if not row["uniform_qualified"] or not row["correlated_qualified"]:raise ValueError("uncertified architecture")
    s,_=make_arm(row["base_spec"]);s,_=permute_data(s,row["permutation"]);return s

def one(job):
    arm,axis,p,n,seed,path,primary_only=job;s=arm_schedule(arm,path.parent)
    joint,stats=export_r39_memory(s,axis,3,p,joint=True);split,_=export_r39_memory(s,axis,3,p,joint=False)
    m=joint.circuit.detector_error_model(approximate_disjoint_errors=bool(p["correlated_idle"]))
    ms=split.circuit.detector_error_model(approximate_disjoint_errors=bool(p["correlated_idle"]))
    columns=split_projection(joint,split)
    d,l=joint.circuit.compile_detector_sampler(seed=seed).sample(n,separate_observables=True)
    t0=time.monotonic();rec=FaultAwareRecovery(m,ms,columns);setup=time.monotonic()-t0
    modes=MODES[:3] if primary_only else MODES
    pvals={k:[] for k in modes};valid={"split_path_valid":0,"r39_valid":0}
    t0=time.monotonic()
    for x in d:
        result,v=rec.decode_all(x,primary_only=primary_only)
        for k,r in result.items():pvals[k].append([(r>>j)&1 for j in range(s.code.k)])
        for k,vv in v.items():valid[k]+=vv
    elapsed=time.monotonic()-t0
    pred={k:np.asarray(v,dtype=bool) for k,v in pvals.items()}
    # Independently compare actual prior entry points. Full split replay is
    # additionally retained for independent baseline timing, not used to tune.
    prefix=min(32,n) if primary_only else n
    ext,extsetup,exttime=tesseract_predict(ms,d[:prefix,columns],"bounded")
    if not np.array_equal(ext,pred["split"][:prefix]):raise ArithmeticError("split external path prediction differs")
    r39=ConditionalRecovery(m,columns);old=[];oldinvalid=0;t=time.monotonic()
    for x,b in zip(d[:prefix],ext):
        fb=int.from_bytes(np.packbits(b,bitorder="little").tobytes(),"little")
        v,vv=r39.decode(x,fb);oldinvalid+=not vv;old.append([(v>>j)&1 for j in range(s.code.k)])
    oldtime=time.monotonic()-t
    if not np.array_equal(np.asarray(old,dtype=bool),pred["r39-conditional"][:prefix]):
        raise ArithmeticError("conditional entry point parity")
    results={k:outcome(v,l,n,exttime if k=="split" and not primary_only else oldtime if k=="r39-conditional" and not primary_only else elapsed) for k,v in pred.items()}
    # R40 reported time is for joint suite inclusive of both R40 modes,
    # split path extraction and R39 candidate; no inflated isolated speedup.
    paired={}
    for k in modes[1:]:
        bf=np.any(pred["split"]!=l,axis=1);f=np.any(pred[k]!=l,axis=1)
        paired[k]={"rescued":int(np.count_nonzero(bf&~f)),"regressed":int(np.count_nonzero(~bf&f))}
    f=path.with_suffix(".npz")
    data={"detectors":np.packbits(d,axis=1,bitorder="little"),"truth":np.packbits(l,axis=1,bitorder="little"),
        "detector_count":np.array(m.num_detectors),"logical_count":np.array(m.num_observables),
        "split_columns":np.array(columns,dtype=np.int32)}
    data.update({k:np.packbits(v,axis=1,bitorder="little") for k,v in pred.items()})
    np.savez_compressed(f,**data)
    row={"arm":arm,"axis":axis,"profile":p,"shots":n,"seed":seed,"resources":stats,"data":s.n,"logical":s.code.k,
        "results":results,"paired_vs_split":paired,"valid_counts":valid,"independent_r39_invalid":oldinvalid,
        "suite_seconds":elapsed,"primary_only":primary_only,"prior_replay_prefix":prefix,"setup_seconds":setup,"split_setup_seconds":extsetup,
        "joint_circuit_sha256":hashlib.sha256(str(joint.circuit).encode()).hexdigest(),
        "joint_dem_sha256":hashlib.sha256(str(m).encode()).hexdigest(),"split_dem_sha256":hashlib.sha256(str(ms).encode()).hexdigest(),
        "sample_file":f.name,"sample_sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"detector_sha256":hash_array(d),"truth_sha256":hash_array(l),
        "versions":{k:importlib.metadata.version(k) for k in ("stim","tesseract-decoder","ldpc","numpy","scipy")}}
    path.write_text(json.dumps(row,indent=2)+"\n")
    print(arm,axis,p["cnot"],n,{k:v["failures"] for k,v in results.items()},round(elapsed,2),flush=True)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--phase",choices=["dev","holdout"],required=True)
    p.add_argument("--workers",type=int,default=3);p.add_argument("--primary-only",action="store_true");a=p.parse_args();out=a.out
    if a.phase=="dev":
        jobs=[(arm,axis,PROFILES[0],300,401000+10*i+j,out/f"dev-{i}-{j}.json",False) for i,arm in enumerate(ARMS) for j,axis in enumerate(("X","Z"))]
    else:
        jobs=[(arm,axis,prof,1000,402000+100*k+10*i+j,out/f"holdout-{k}-{i}-{j}.json",a.primary_only) for k,prof in enumerate(PROFILES)
            for i,arm in enumerate(ARMS) for j,axis in enumerate(("X","Z"))]
    todo=[j for j in jobs if not j[-2].exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(one,todo))
    rows=[json.loads(j[-2].read_text()) for j in jobs]
    totals={k:sum(r["results"][k]["failures"] for r in rows) for k in MODES if all(k in r["results"] for r in rows)}
    selected=min(MODES,key=lambda k:(totals[k],MODES.index(k))) if a.phase=="dev" else json.loads((out/"dev-summary.json").read_text())["selected"]
    summary={"selected":selected,"all_mode_totals":totals}
    groups=[]
    for pr in (PROFILES[:1] if a.phase=="dev" else PROFILES):
        for arm in ARMS:
            block=[r for r in rows if r["arm"]==arm and r["profile"]==pr]
            n=sum(r["shots"] for r in block);rs={}
            for k in MODES:
                if not all(k in r["results"] for r in block):continue
                f=sum(r["results"][k]["failures"] for r in block)
                rs[k]={"failures":f,"shots":n,"rate":f/n,"wilson_95":interval(f,n),
                    "decode_seconds":sum(r["results"][k]["decode_seconds"] for r in block)}
            groups.append({"arm":arm,"profile":pr,"resources":block[0]["resources"],"results":rs})
    summary["groups"]=groups
    (out/f"{a.phase}-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(a.phase,"selected",selected,totals,flush=True)
if __name__=="__main__":main()
