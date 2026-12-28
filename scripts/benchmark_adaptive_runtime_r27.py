"""Independent held-out, actual sequential decoder latency vs exact R18 baseline."""
import argparse,json,time,collections,hashlib
from pathlib import Path
import numpy as np
from axiom_gtc.independent_stim_memory import export_stim_memory,split_projection
from axiom_gtc.information_css_schedule import event_signatures
from axiom_gtc.adaptive_detector_portfolio import AdaptiveDetectorPortfolio
from benchmark_correlated_detector_r18 import setup_arm,Decoder
from benchmark_independent_qec import integers
from benchmark_tesseract_reference import interval
def one(arm,axis,rate,shots,seed,*,save_samples=None):
    s,r=setup_arm(arm,0);p={k:rate for k in ("cnot","prep","idle","readout")};p["correlated_idle"]=0.
    j=export_stim_memory(s,axis,3,p);sp=export_stim_memory(s,axis,3,p,joint=False)
    d,truth=j.circuit.compile_detector_sampler(seed=seed).sample(shots,separate_observables=True);sd=d[:,split_projection(j,sp)]
    if save_samples:
        save_samples.mkdir(parents=True,exist_ok=True)
        name=f"{arm}-{axis}-{rate}-{seed}.npz";np.savez_compressed(save_samples/name,detectors=np.packbits(d,axis=1,bitorder="little"),truth=np.packbits(truth,axis=1,bitorder="little"),split_columns=np.array(split_projection(j,sp),np.int32),detector_count=np.array(j.circuit.num_detectors),logical_count=np.array(s.code.k))
    es=event_signatures(s);setup={};arms={}
    for mode in ("baseline","accurate","fast"):
        start=time.perf_counter();arms[mode]=Decoder(s,r,axis,3,p,es,"split-fast-portfolio") if mode=="baseline" else AdaptiveDetectorPortfolio(s,r,axis,3,p,policy=mode,events=es);setup[mode]=time.perf_counter()-start
    fail=collections.Counter();elapsed=collections.Counter();invalid=collections.Counter();paired=collections.defaultdict(collections.Counter);hashes={k:hashlib.sha256() for k in arms}
    for i,(ds,jd,t) in enumerate(zip(integers(sd),integers(d),integers(truth))):
        errors={}
        order=("baseline","accurate","fast") if i%2==0 else ("fast","accurate","baseline")
        for mode in order:
            dec=arms[mode];start=time.perf_counter()
            v,valid,_=dec.decode(ds) if mode=="baseline" else dec.decode(ds,jd)
            elapsed[mode]+=time.perf_counter()-start
            errors[mode]=bool(v!=t or not valid);fail[mode]+=errors[mode];invalid[mode]+=not valid
            hashes[mode].update(int(v).to_bytes(2,"little")+bytes([valid]))
        for mode in ("accurate","fast"):
            paired[mode]["rescued"]+=errors["baseline"] and not errors[mode];paired[mode]["regressed"]+=not errors["baseline"] and errors[mode]
    return {"arm":arm,"axis":axis,"rate":rate,"shots":shots,"seed":seed,"resources":{"data":s.n,"logical":s.code.k,"wires":s.max_wire},"results":{m:{"failures":fail[m],"invalid":invalid[m],"wilson95":interval(fail[m],shots),"decode_seconds":elapsed[m],"setup_seconds":setup[m],"prediction_sha256":hashes[m].hexdigest(),"stats":dict(arms[m].stats) if m!="baseline" else {}} for m in arms},"paired":{k:dict(v) for k,v in paired.items()},"detector_sha256":hashlib.sha256(np.packbits(d,axis=1,bitorder="little").tobytes()).hexdigest(),"truth_sha256":hashlib.sha256(np.packbits(truth,axis=1,bitorder="little").tobytes()).hexdigest(),"sample_file":name if save_samples else None}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--arm",default="parallel-shear8-64-full-cross2");p.add_argument("--rate",type=float,default=.005);p.add_argument("--shots",type=int,default=200);p.add_argument("--seed",type=int,default=313901);p.add_argument("--axis",choices=("X","Z"));p.add_argument("--save-samples",type=Path);a=p.parse_args()
    rows=[]
    for i,axis in enumerate(("X","Z")):
        if a.axis and a.axis!=axis:continue
        row=one(a.arm,axis,a.rate,a.shots,a.seed+i,save_samples=a.save_samples);rows.append(row);print(row,flush=True)
        a.out.write_text(json.dumps({"scope":"fresh fixed-policy heldout physical Stim memory; actual sequential elapsed time","rows":rows},indent=2)+"\n")
