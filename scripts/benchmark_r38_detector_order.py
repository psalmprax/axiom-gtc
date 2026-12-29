"""Exploratory equal-budget detector traversal. Reuses raw primary samples."""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import binomtest
from benchmark_r38_codesign import physical,profile
from benchmark_independent_qec import outcome,hash_array
from axiom_gtc.independent_stim_memory import export_stim_memory
from axiom_gtc.r38_steady_memory import export_steady_memory
from axiom_gtc.r38_detector_order import ORDERS,decode_order

def one(args):
    path,mode,limit,out=args
    row=json.loads(path.read_text())
    source=path.parent/row["sample_file"]
    if hashlib.sha256(source.read_bytes()).hexdigest()!=row["sample_sha256"]:raise ValueError("sample hash")
    z=np.load(source,allow_pickle=False);n=min(limit,row["shots"])
    d=np.unpackbits(z["detectors"][:n],axis=1,count=int(z["detector_count"]),bitorder="little").astype(bool)
    truth=np.unpackbits(z["truth"][:n],axis=1,count=int(z["logical_count"]),bitorder="little").astype(bool)
    base=np.unpackbits(z["pred"][:n],axis=1,count=int(z["logical_count"]),bitorder="little").astype(bool)
    s,_,fused=physical(row["arm"]);axis=row["axis"];p=row["p"]
    if fused:c,_=export_steady_memory(s,axis,3,profile(p))
    else:c=export_stim_memory(s,axis,3,profile(p),joint=False)
    m=c.circuit.detector_error_model()
    if hashlib.sha256(str(m).encode()).hexdigest()!=row["dem_sha256"]:raise ValueError("DEM mismatch")
    pred,setup,t,order=decode_order(m,d,mode)
    if mode=="index" and not np.array_equal(pred,base):raise ArithmeticError("index prediction mismatch")
    fail=np.any(pred!=truth,axis=1);bf=np.any(base!=truth,axis=1)
    rescue=int(np.count_nonzero(bf&~fail));regress=int(np.count_nonzero(~bf&fail))
    result={"arm":row["arm"],"axis":axis,"p":p,"mode":mode,"sample":source.name,"selected_prefix":n,
        "baseline_failures":int(bf.sum()),"result":outcome(pred,truth,n,t),"setup_seconds":setup,
        "rescued":rescue,"regressed":regress,"paired_p":float(binomtest(rescue,rescue+regress).pvalue) if rescue+regress else 1.,
        "order":list(order),"prediction_sha256":hash_array(pred)}
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(row["arm"],axis,p,mode,result["result"]["failures"],"vs",result["baseline_failures"],round(t,2),flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=["development","holdout"],required=True);parser.add_argument("--workers",type=int,default=2)
    a=parser.parse_args();out=a.out
    if a.phase=="development":
        jobs=[(out/f"dev-2-{axis}.json",mode,400,out/f"order-dev-{axis}-{mode}.json") for axis in (0,1) for mode in ORDERS]
    else:
        selected=json.loads((out/"order-development.json").read_text())["selected"]
        jobs=[(out/f"holdout-{rate}-{arm}-{axis}.json",selected,limit,out/f"order-holdout-{rate}-{arm}-{axis}.json")
            for rate,limit in ((0,500),(1,300)) for arm in range(4) for axis in range(2)]
        if any(not j[0].exists() for j in jobs):raise ValueError("primary panel incomplete")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(one,jobs))
    if a.phase=="development":
        sums={mode:sum(r["result"]["failures"] for r in rows if r["mode"]==mode) for mode in ORDERS}
        selected=min(ORDERS,key=lambda mode:(sums[mode],ORDERS.index(mode)))
        (out/"order-development.json").write_text(json.dumps({"totals":sums,"selected":selected},indent=2)+"\n")
        print("selected",selected,sums,flush=True)
    else:
        groups=[]
        for p in (.002,.005):
            for arm in dict.fromkeys(r["arm"] for r in rows):
                block=[r for r in rows if r["arm"]==arm and r["p"]==p]
                rescue=sum(r["rescued"] for r in block);regress=sum(r["regressed"] for r in block)
                groups.append({"arm":arm,"p":p,"shots":sum(r["selected_prefix"] for r in block),
                    "failures":sum(r["result"]["failures"] for r in block),
                    "baseline_failures":sum(r["baseline_failures"] for r in block),"rescued":rescue,"regressed":regress,
                    "paired_p":float(binomtest(rescue,rescue+regress).pvalue) if rescue+regress else 1.,
                    "decode_seconds":sum(r["result"]["decode_seconds"] for r in block)})
        (out/"order-holdout-summary.json").write_text(json.dumps({"selected":selected,"groups":groups},indent=2)+"\n")
if __name__=="__main__":main()
