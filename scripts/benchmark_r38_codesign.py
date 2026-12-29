"""Reproduce the preregistered physical memory co-design panel."""
import argparse,hashlib,importlib.metadata,json,math,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import fisher_exact
from benchmark_correlated_detector_r18 import setup_arm
from benchmark_independent_qec import tesseract_predict,hash_array,outcome
from benchmark_tesseract_reference import interval
from axiom_gtc.independent_stim_memory import export_stim_memory,projected_dem_marginals
from axiom_gtc.r38_steady_memory import export_steady_memory,reduce_redundant_checks

R18="R18-cross2-isolated";IBM="IBM-BB72-isolated";IBMF="R38-BB72-fused"
CANDIDATES=("R38-cross2-fused","R38-cross2-56checks-fused","R38-cross2-60checks-fused")
AXES=("X","Z")

def physical(arm):
    if arm not in (R18,IBM,IBMF,*CANDIDATES):raise ValueError("arm")
    s,_=setup_arm("bb72-native" if arm in (IBM,IBMF) else "parallel-shear8-64-full-cross2",0)
    cert=None
    if "56checks" in arm:s,cert=reduce_redundant_checks(s,28)
    if "60checks" in arm:s,cert=reduce_redundant_checks(s,30)
    return s,cert,arm not in (R18,IBM)

def profile(p,idle=None):
    return {"cnot":p,"prep":p,"readout":p,"idle":p if idle is None else idle,"correlated_idle":0.0}

def isolated_stats(s,rounds):
    return {"extraction_ticks":len(s.ticks)*rounds,"total_wires":s.max_wire,
            **{k:s.counts[k]*rounds for k in ("cnot","prep","idle","readout")},
            "merge_read_reset":0,"final_data_readout":s.n}

def one(args):
    arm,axis,p,n,seed,path=args
    s,cert,fused=physical(arm)
    if fused:
        obj,stats=export_steady_memory(s,axis,3,profile(p))
    else:
        obj=export_stim_memory(s,axis,3,profile(p),joint=False);stats=isolated_stats(s,3)
    c=obj.circuit
    dem=c.detector_error_model()
    sd,truth=c.compile_detector_sampler(seed=seed).sample(n,separate_observables=True)
    # Independent old exporter equivalence for all other noise mechanisms.
    a=export_stim_memory(s,axis,3,profile(p,0.),joint=False)
    b,_=export_steady_memory(s,axis,3,profile(p,0.),fused=fused,fold_final=fused)
    u=projected_dem_marginals(a.circuit.detector_error_model());v=projected_dem_marginals(b.circuit.detector_error_model())
    delta=max((abs(u.get(q,0.)-v.get(q,0.)) for q in u.keys()|v.keys()),default=0.)
    if delta>1e-14:raise ArithmeticError("non-idle physical channels changed")
    z,_=export_steady_memory(s,axis,3,profile(0.),fused=fused,fold_final=fused)
    zd,zl=z.circuit.compile_detector_sampler(seed=seed+70000).sample(16,separate_observables=True)
    if zd.any() or zl.any():raise ArithmeticError("noiseless negative control")
    pred,setup,t=tesseract_predict(dem,sd,"bounded")
    if pred.shape!=truth.shape:raise ArithmeticError("prediction shape")
    result={**outcome(pred,truth,n,t),"setup_seconds":setup}
    try:
        g=c.detector_error_model(decompose_errors=True)
        import pymatching
        m=pymatching.Matching.from_detector_error_model(g)
        gp=m.decode_batch(sd)
        strict={"status":"decoded","failures":int(np.any(gp!=truth,axis=1).sum())}
    except (ValueError,RuntimeError) as e:
        strict={"status":"refused","reason":str(e)[:400]}
    f=path.with_suffix(".npz")
    np.savez_compressed(f,detectors=np.packbits(sd,axis=1,bitorder="little"),
        truth=np.packbits(truth,axis=1,bitorder="little"),pred=np.packbits(pred,axis=1,bitorder="little"),
        detector_count=np.array(dem.num_detectors),logical_count=np.array(dem.num_observables))
    row={"arm":arm,"axis":axis,"p":p,"shots":n,"seed":seed,"rounds":3,"data":s.n,"logical":s.code.k,
         "resources":stats,"reduced_check_certificate":cert,"result":result,
         "noiseless_control":16,"nonidle_dem_max_error":delta,"strict_pymatching":strict,
         "circuit_sha256":hashlib.sha256(str(c).encode()).hexdigest(),"dem_sha256":hashlib.sha256(str(dem).encode()).hexdigest(),
         "detector_sha256":hash_array(sd),"truth_sha256":hash_array(truth),"sample_file":f.name,
         "sample_sha256":hashlib.sha256(f.read_bytes()).hexdigest(),
         "versions":{k:importlib.metadata.version(k) for k in ("stim","tesseract-decoder","pymatching","numpy","scipy")}}
    path.write_text(json.dumps(row,indent=2)+"\n")
    print(arm,axis,p,n,result["failures"],round(t,2),flush=True)
    return row

def panel(jobs,workers):
    # A completed row may be reused only when its complete declared identity matches.
    todo=[]
    for job in jobs:
        arm,axis,p,n,seed,path=job
        if path.exists():
            row=json.loads(path.read_text())
            f=path.parent/row["sample_file"]
            if (row["arm"],row["axis"],row["p"],row["shots"],row["seed"])!=(arm,axis,p,n,seed) or not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=row["sample_sha256"]:
                raise ValueError("incompatible row")
        else:todo.append(job)
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:list(pool.map(one,todo))
    return [json.loads(job[-1].read_text()) for job in jobs]

def aggregate(rows):
    a=rows[0];f=sum(x["result"]["failures"] for x in rows);n=sum(x["shots"] for x in rows)
    return {"arm":a["arm"],"p":a["p"],"failures":f,"shots":n,"rate":f/n,"wilson_95":interval(f,n),
        "decode_seconds":sum(x["result"]["decode_seconds"] for x in rows),"resources":a["resources"]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True);parser.add_argument("--phase",choices=("development","holdout"),required=True)
    parser.add_argument("--workers",type=int,default=2);args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    if args.phase=="development":
        jobs=[(arm,axis,.005,400,382000+10*i+j,out/f"dev-{i}-{j}.json") for i,arm in enumerate(CANDIDATES) for j,axis in enumerate(AXES)]
        rows=panel(jobs,args.workers)
        summary=[aggregate([r for r in rows if r["arm"]==arm]) for arm in CANDIDATES]
        win=min(summary,key=lambda x:(x["failures"],x["resources"]["cnot"],CANDIDATES.index(x["arm"])))
        (out/"development.json").write_text(json.dumps({"rows":summary,"selected":win["arm"]},indent=2)+"\n")
        print("selected",win["arm"],flush=True);return
    selected=json.loads((out/"development.json").read_text())["selected"]
    arms=(R18,IBM,IBMF,selected)
    jobs=[(arm,axis,p,n,383000+100*k+10*i+j,out/f"holdout-{k}-{i}-{j}.json") for k,(p,n) in enumerate(((.002,2000),(.005,1000)))
          for i,arm in enumerate(arms) for j,axis in enumerate(AXES)]
    rows=panel(jobs,args.workers)
    summary=[];tests=[]
    for p in (.002,.005):
        group=[aggregate([r for r in rows if r["arm"]==a and r["p"]==p]) for a in arms]
        summary.append({"p":p,"arms":group})
        candidate=group[-1]
        for base in (group[0],group[2]):
            f,n=candidate["failures"],candidate["shots"];g,m=base["failures"],base["shots"]
            tests.append({"p":p,"candidate":candidate["arm"],"base":base["arm"],"fisher_p":float(fisher_exact([[f,n-f],[g,m-g]]).pvalue)})
    last=0.
    for i,test in enumerate(sorted(tests,key=lambda x:x["fisher_p"])):
        last=max(last,min(1.,test["fisher_p"]*(len(tests)-i)));test["holm_adjusted_p"]=last
    (out/"holdout-summary.json").write_text(json.dumps({"selected":selected,"panel":summary,"comparisons":tests},indent=2)+"\n")

if __name__=="__main__":main()
