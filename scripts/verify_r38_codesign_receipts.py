"""Recompute all primary receipt facts and independently regenerate Stim shots."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from benchmark_r38_codesign import physical,profile
from benchmark_independent_qec import hash_array
from axiom_gtc.independent_stim_memory import export_stim_memory
from axiom_gtc.r38_steady_memory import export_steady_memory

def verify(path):
    row=json.loads(path.read_text())
    source=path.parent/row["sample_file"]
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row["sample_sha256"]
    z=np.load(source,allow_pickle=False)
    d=np.unpackbits(z["detectors"],axis=1,count=int(z["detector_count"]),bitorder="little").astype(bool)
    truth=np.unpackbits(z["truth"],axis=1,count=int(z["logical_count"]),bitorder="little").astype(bool)
    pred=np.unpackbits(z["pred"],axis=1,count=int(z["logical_count"]),bitorder="little").astype(bool)
    assert d.shape[0]==truth.shape[0]==pred.shape[0]==row["shots"]
    assert hash_array(d)==row["detector_sha256"] and hash_array(truth)==row["truth_sha256"]
    assert hash_array(pred)==row["result"]["prediction_sha256"]
    diff=pred^truth
    assert int(np.any(diff,axis=1).sum())==row["result"]["failures"]
    assert int(diff.sum())==row["result"]["logical_bit_failures"]
    s,_,fused=physical(row["arm"]);p=profile(row["p"])
    if fused:c,_=export_steady_memory(s,row["axis"],3,p)
    else:c=export_stim_memory(s,row["axis"],3,p,joint=False)
    assert hashlib.sha256(str(c.circuit).encode()).hexdigest()==row["circuit_sha256"]
    assert hashlib.sha256(str(c.circuit.detector_error_model()).encode()).hexdigest()==row["dem_sha256"]
    check_d,check_truth=c.circuit.compile_detector_sampler(seed=row["seed"]).sample(row["shots"],separate_observables=True)
    assert np.array_equal(d,check_d) and np.array_equal(truth,check_truth)
    return {"file":path.name,"shots":row["shots"],"failures":row["result"]["failures"],"sample_sha256":row["sample_sha256"]}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);a=parser.parse_args()
    paths=sorted(a.out.glob("dev-?-?.json"))+sorted(a.out.glob("holdout-?-?-?.json"))
    rows=[verify(p) for p in paths]
    assert len(rows)==22
    r={"verified_rows":len(rows),"physical_shots":sum(x["shots"] for x in rows),"scope":"all arrays, hashes, binary prediction counts and regenerated physical samples; not a second decoder implementation", "rows":rows}
    (a.out/"independent-replay.json").write_text(json.dumps(r,indent=2)+"\n")
    print("verified",len(rows),"rows",r["physical_shots"],"freshly regenerated matching shots",flush=True)
if __name__=="__main__":main()
