"""Fresh matched physical homogeneous and heterogeneous/correlated memory."""
import argparse,json,hashlib,time,importlib.metadata
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import fisher_exact
from benchmark_r38_codesign import physical, R18, IBM, IBMF
from benchmark_independent_qec import tesseract_predict,hash_array,outcome
from benchmark_tesseract_reference import interval
from axiom_gtc.independent_stim_memory import split_projection
from axiom_gtc.r39_physical_memory import export_r39_memory

ARMS=("R38-cross2-60checks-fused",IBMF)
PROFILES=(
    {"cnot":.005,"prep":.005,"readout":.005,"idle":.005,"correlated_idle":0.},
    {"cnot":.004,"prep":.002,"readout":.008,"idle":.0015,"correlated_idle":.0003}
)
def one(job):
    arm,axis,p,n,seed,path=job
    s,_,_=physical(arm)
    obj,stats=export_r39_memory(s,axis,3,p,joint=True)
    split,_=export_r39_memory(s,axis,3,p,joint=False)
    m=obj.circuit.detector_error_model(approximate_disjoint_errors=bool(p["correlated_idle"]))
    ms=split.circuit.detector_error_model(approximate_disjoint_errors=bool(p["correlated_idle"]))
    d,truth=obj.circuit.compile_detector_sampler(seed=seed).sample(n,separate_observables=True)
    columns=split_projection(obj,split);ds=d[:,columns]
    pred,setup,t=tesseract_predict(ms,ds,"bounded")
    result={**outcome(pred,truth,n,t),"setup_seconds":setup}
    z,_=export_r39_memory(s,axis,3,{k:0. for k in p},joint=True)
    zd,zl=z.circuit.compile_detector_sampler(seed=seed+70000).sample(16,separate_observables=True)
    assert not zd.any() and not zl.any()
    f=path.with_suffix(".npz")
    np.savez_compressed(f,detectors=np.packbits(d,axis=1,bitorder="little"),truth=np.packbits(truth,axis=1,bitorder="little"),
        pred=np.packbits(pred,axis=1,bitorder="little"),split_columns=np.array(columns,dtype=np.int32),
        detector_count=np.array(m.num_detectors),logical_count=np.array(m.num_observables))
    row={"arm":arm,"axis":axis,"profile":p,"seed":seed,"shots":n,"rounds":3,"data":s.n,"logical":s.code.k,"resources":stats,
        "result":result,"joint_circuit_sha256":hashlib.sha256(str(obj.circuit).encode()).hexdigest(),
        "joint_dem_sha256":hashlib.sha256(str(m).encode()).hexdigest(),"split_dem_sha256":hashlib.sha256(str(ms).encode()).hexdigest(),
        "detector_sha256":hash_array(d),"truth_sha256":hash_array(truth),"sample_file":f.name,
        "sample_sha256":hashlib.sha256(f.read_bytes()).hexdigest(),
        "versions":{k:importlib.metadata.version(k) for k in ("stim","tesseract-decoder","ldpc","numpy","scipy")},
        "noiseless_control":16}
    path.write_text(json.dumps(row,indent=2)+"\n")
    print(arm,axis,p["cnot"],p["correlated_idle"],n,result["failures"],round(t,2),flush=True)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--phase",choices=["dev","holdout"],required=True)
    p.add_argument("--workers",type=int,default=3);a=p.parse_args();out=a.out
    if a.phase=="dev":
        jobs=[(arm,axis,PROFILES[0],400,391000+10*i+j,out/f"dev-{i}-{j}.json") for i,arm in enumerate(ARMS) for j,axis in enumerate(("X","Z"))]
    else:
        jobs=[(arm,axis,prof,1000,392000+100*k+10*i+j,out/f"holdout-{k}-{i}-{j}.json") for k,prof in enumerate(PROFILES)
            for i,arm in enumerate(ARMS) for j,axis in enumerate(("X","Z"))]
    todo=[j for j in jobs if not j[-1].exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(one,todo))
    rows=[json.loads(j[-1].read_text()) for j in jobs]
    groups=[]
    for pr in (PROFILES[:1] if a.phase=="dev" else PROFILES):
        r=[]
        for arm in ARMS:
            block=[x for x in rows if x["arm"]==arm and x["profile"]==pr]
            f=sum(x["result"]["failures"] for x in block);n=sum(x["shots"] for x in block)
            r.append({"arm":arm,"failures":f,"shots":n,"rate":f/n,"wilson_95":interval(f,n),
                "resources":block[0]["resources"],"decode_seconds":sum(x["result"]["decode_seconds"] for x in block)})
        f,n=r[0]["failures"],r[0]["shots"];g,m=r[1]["failures"],r[1]["shots"]
        groups.append({"profile":pr,"arms":r,"fisher_p":float(fisher_exact([[f,n-f],[g,m-g]]).pvalue)})
    last=0.
    for i,r in enumerate(sorted(groups,key=lambda q:q["fisher_p"])):
        last=max(last,min(1.,r["fisher_p"]*(len(groups)-i)));r["holm_adjusted_p"]=last
    (out/f"{a.phase}-summary.json").write_text(json.dumps({"groups":groups},indent=2)+"\n")
if __name__=="__main__":main()
