"""Regenerate physical samples, verify every saved decoder/count/hash; exact stats."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import binomtest,fisher_exact
from benchmark_r40_codesign import arm_schedule,ARMS,MODES
from benchmark_r39_noise import PROFILES
from benchmark_independent_qec import hash_array
from axiom_gtc.r39_physical_memory import export_r39_memory

def holm(rows,planned):
    last=0.
    for i,r in enumerate(sorted(rows,key=lambda x:x["p"])):
        last=max(last,min(1.,r["p"]*(planned-i)));r["holm_adjusted_p"]=last

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    paths=sorted(a.out.glob("dev-?-?.json"))+sorted(a.out.glob("holdout-?-?-?.json"))
    rows=[];stats=[]
    selected=json.loads((a.out/"dev-summary.json").read_text())["selected"]
    for path in paths:
        r=json.loads(path.read_text());f=a.out/r["sample_file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r["sample_sha256"]
        z=np.load(f,allow_pickle=False);nd=int(z["detector_count"]);k=int(z["logical_count"])
        d=np.unpackbits(z["detectors"],axis=1,count=nd,bitorder="little").astype(bool);l=np.unpackbits(z["truth"],axis=1,count=k,bitorder="little").astype(bool)
        assert hash_array(d)==r["detector_sha256"] and hash_array(l)==r["truth_sha256"]
        s=arm_schedule(r["arm"],a.out);c,_=export_r39_memory(s,r["axis"],3,r["profile"],joint=True)
        assert hashlib.sha256(str(c.circuit).encode()).hexdigest()==r["joint_circuit_sha256"]
        dd,ll=c.circuit.compile_detector_sampler(seed=r["seed"]).sample(r["shots"],separate_observables=True)
        assert np.array_equal(dd,d) and np.array_equal(ll,l)
        preds={}
        for mode in MODES:
            if mode not in r["results"]:continue
            pred=np.unpackbits(z[mode],axis=1,count=k,bitorder="little").astype(bool)
            assert hash_array(pred)==r["results"][mode]["prediction_sha256"]
            assert int(np.any(pred!=l,axis=1).sum())==r["results"][mode]["failures"]
            preds[mode]=np.any(pred!=l,axis=1)
        if path.name.startswith("holdout"):
            st={"arm":r["arm"],"profile":r["profile"],"shots":r["shots"],"results":r["results"]}
            for mode in ("split","r39-conditional"):
                bf=preds[mode];f=preds[selected]
                st[mode]={"rescued":int(np.count_nonzero(bf&~f)),"regressed":int(np.count_nonzero(~bf&f))}
            stats.append(st)
        rows.append({"row":path.name,"shots":r["shots"],"sample_sha256":r["sample_sha256"]})
    (a.out/"independent-replay.json").write_text(json.dumps({"rows":rows,"shots":sum(r["shots"] for r in rows),
        "scope":"all available physical samples independently regenerated and exact prediction hashes/counts checked"},indent=2)+"\n")
    paired=[];architectural=[]
    for arm in ARMS:
        for prof in PROFILES:
            block=[r for r in stats if r["arm"]==arm and r["profile"]==prof]
            if len(block)!=2:continue
            for mode in ("split","r39-conditional"):
                rescue=sum(r[mode]["rescued"] for r in block);regress=sum(r[mode]["regressed"] for r in block)
                paired.append({"arm":arm,"profile":prof,"base":mode,"selected":selected,
                    "shots":sum(r["shots"] for r in block),"rescued":rescue,"regressed":regress,
                    "base_failures":sum(r["results"][mode]["failures"] for r in block),
                    "selected_failures":sum(r["results"][selected]["failures"] for r in block),
                    "p":float(binomtest(rescue,rescue+regress).pvalue) if rescue+regress else 1.})
    for prof in PROFILES:
        aa=[r for r in stats if r["arm"]==ARMS[0] and r["profile"]==prof]
        if len(aa)!=2:continue
        for arm in ARMS[1:]:
            bb=[r for r in stats if r["arm"]==arm and r["profile"]==prof]
            if len(bb)!=2:continue
            f=sum(r["results"][selected]["failures"] for r in aa);g=sum(r["results"][selected]["failures"] for r in bb)
            n=sum(r["shots"] for r in aa);m=sum(r["shots"] for r in bb)
            architectural.append({"candidate":ARMS[0],"reference":arm,"profile":prof,"decoder":selected,
                "candidate_failures":f,"reference_failures":g,"candidate_shots":n,"reference_shots":m,
                "p":float(fisher_exact([[f,n-f],[g,m-g]]).pvalue)})
    holm(paired,12);holm(architectural,4)
    (a.out/"paired-and-architecture.json").write_text(json.dumps({"selected":selected,"paired":paired,"architecture":architectural},indent=2)+"\n")
    print("verified",len(rows),"physical rows",sum(r["shots"] for r in rows),"shots; paired",len(paired),"architecture",len(architectural))
if __name__=="__main__":main()
