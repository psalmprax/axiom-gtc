"""Verify raw receipt arrays and reproduce physical samples from pinned Stim."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from benchmark_r38_codesign import physical
from benchmark_independent_qec import hash_array
from axiom_gtc.r39_physical_memory import export_r39_memory

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[]
    for path in sorted(a.out.glob("dev-?-?.json"))+sorted(a.out.glob("holdout-?-?-?.json")):
        row=json.loads(path.read_text());f=a.out/row["sample_file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest()==row["sample_sha256"]
        z=np.load(f,allow_pickle=False);n=row["shots"];nd=int(z["detector_count"]);k=int(z["logical_count"])
        d=np.unpackbits(z["detectors"],axis=1,count=nd,bitorder="little").astype(bool);l=np.unpackbits(z["truth"],axis=1,count=k,bitorder="little").astype(bool)
        pred=np.unpackbits(z["pred"],axis=1,count=k,bitorder="little").astype(bool)
        assert hash_array(d)==row["detector_sha256"] and hash_array(l)==row["truth_sha256"]
        assert hash_array(pred)==row["result"]["prediction_sha256"] and int(np.any(pred!=l,axis=1).sum())==row["result"]["failures"]
        s,_,_=physical(row["arm"]);c,_=export_r39_memory(s,row["axis"],3,row["profile"],joint=True)
        assert hashlib.sha256(str(c.circuit).encode()).hexdigest()==row["joint_circuit_sha256"]
        dd,ll=c.circuit.compile_detector_sampler(seed=row["seed"]).sample(n,separate_observables=True)
        assert np.array_equal(dd,d) and np.array_equal(ll,l)
        cr=json.loads((a.out/f"conditional-{path.name}").read_text());cf=a.out/cr["prediction_file"]
        assert hashlib.sha256(cf.read_bytes()).hexdigest()==cr["prediction_file_sha256"]
        cp=np.unpackbits(np.load(cf,allow_pickle=False)["pred"],axis=1,count=k,bitorder="little").astype(bool)
        assert hash_array(cp)==cr["result"]["prediction_sha256"] and int(np.any(cp!=l,axis=1).sum())==cr["result"]["failures"]
        rows.append({"row":path.name,"shots":n,"sample_sha256":row["sample_sha256"]})
    assert len(rows)==12
    (a.out/"independent-replay.json").write_text(json.dumps({"rows":rows,"physical_shots":sum(r["shots"] for r in rows),"scope":"exact physical sample regeneration and all saved prediction/count/hash checks; not an independent decoder implementation"},indent=2)+"\n")
    print("verified",len(rows),sum(r["shots"] for r in rows),"shots")
if __name__=="__main__":main()
