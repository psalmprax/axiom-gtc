"""Decode the exact same raw physical sample arrays with conditional projection."""
import argparse,json,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import binomtest
from benchmark_r38_codesign import physical
from benchmark_independent_qec import outcome,hash_array
from axiom_gtc.r39_physical_memory import export_r39_memory
from axiom_gtc.r39_joint_recovery import ConditionalRecovery

def one(args):
    path,out=args
    row=json.loads(path.read_text());p=row["profile"];source=path.parent/row["sample_file"]
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row["sample_sha256"]
    z=np.load(source,allow_pickle=False)
    d=np.unpackbits(z["detectors"],axis=1,count=int(z["detector_count"]),bitorder="little").astype(bool)
    truth=np.unpackbits(z["truth"],axis=1,count=int(z["logical_count"]),bitorder="little").astype(bool)
    base=np.unpackbits(z["pred"],axis=1,count=int(z["logical_count"]),bitorder="little").astype(bool)
    s,_,_=physical(row["arm"]);obj,_=export_r39_memory(s,row["axis"],3,p,joint=True)
    dem=obj.circuit.detector_error_model(approximate_disjoint_errors=bool(p["correlated_idle"]))
    assert hashlib.sha256(str(dem).encode()).hexdigest()==row["joint_dem_sha256"]
    start=time.monotonic();rec=ConditionalRecovery(dem,tuple(int(i) for i in z["split_columns"]));setup=time.monotonic()-start
    pred=[];invalid=0;start=time.monotonic()
    for x,b in zip(d,base):
        fb=int.from_bytes(np.packbits(b,bitorder="little").tobytes(),"little")
        v,valid=rec.decode(x,fb);invalid+=not valid;pred.append([(v>>j)&1 for j in range(s.code.k)])
    elapsed=time.monotonic()-start;pred=np.asarray(pred,dtype=bool);n=len(pred)
    fail=np.any(pred!=truth,axis=1);bf=np.any(base!=truth,axis=1)
    rescue=int(np.count_nonzero(bf&~fail));regress=int(np.count_nonzero(~bf&fail))
    f=out.with_suffix(".npz");np.savez_compressed(f,pred=np.packbits(pred,axis=1,bitorder="little"))
    r={"arm":row["arm"],"axis":row["axis"],"profile":p,"shots":n,"baseline_failures":int(bf.sum()),
        "result":outcome(pred,truth,n,elapsed),"setup_seconds":setup,"invalid_fallback":invalid,"rescued":rescue,"regressed":regress,
        "paired_p":float(binomtest(rescue,rescue+regress).pvalue) if rescue+regress else 1.,
        "sample_sha256":row["sample_sha256"],"prediction_file":f.name,"prediction_file_sha256":hashlib.sha256(f.read_bytes()).hexdigest()}
    out.write_text(json.dumps(r,indent=2)+"\n")
    print(row["arm"],row["axis"],p["cnot"],n,"conditional",r["result"]["failures"],"split",r["baseline_failures"],"elapsed",round(elapsed,2),flush=True)
    return r
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--phase",choices=["dev","holdout"],required=True)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args();out=a.out
    paths=[out/f"dev-{i}-{j}.json" for i in range(2) for j in range(2)] if a.phase=="dev" else [
        out/f"holdout-{k}-{i}-{j}.json" for k in range(2) for i in range(2) for j in range(2)]
    if not all(p.exists() for p in paths):raise ValueError("source panel incomplete")
    jobs=[(path,out/f"conditional-{path.name}") for path in paths]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(one,jobs))
    baseline=sum(r["baseline_failures"] for r in rows);conditional=sum(r["result"]["failures"] for r in rows)
    (out/f"conditional-{a.phase}-summary.json").write_text(json.dumps({"baseline_failures":baseline,"conditional_failures":conditional,
        "selected":"conditional" if conditional<baseline else "split","rows":rows},indent=2)+"\n")
    print("summary",conditional,baseline,flush=True)
if __name__=="__main__":main()
