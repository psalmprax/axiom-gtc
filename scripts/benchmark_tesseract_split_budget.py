"""Decode the same saved split-syndrome prefix with upstream Tesseract default.

Runs only split because unrestricted joint benchmark exceeded the practical
budget in development. Preserve each completed row independently.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from axiom_gtc.independent_stim_memory import export_stim_memory
from benchmark_correlated_detector_r18 import setup_arm,Decoder
from axiom_gtc.information_css_schedule import event_signatures
from benchmark_independent_qec import tesseract_predict,integers,outcome
def one(path,rate,axis,count):
    s,r=setup_arm("parallel-shear8-64-full-cross2",0);profile={k:rate for k in ("cnot","prep","idle","readout")};profile["correlated_idle"]=0.
    m=export_stim_memory(s,axis,3,profile,joint=False).circuit.detector_error_model()
    z=np.load(path,allow_pickle=False);n=min(count,len(z["detectors"]))
    d=np.unpackbits(z["detectors"][:n],axis=1,count=int(z["detector_count"]),bitorder="little").astype(bool)[:,z["split_columns"]]
    truth=np.unpackbits(z["truth"][:n],axis=1,count=int(z["logical_count"]),bitorder="little").astype(bool)
    result={"axis":axis,"rate":rate,"shots":n,"sample_file":path.name,"results":{}}
    for mode in ("bounded","tesseract"):
        pred,setup,t=tesseract_predict(m,d,mode);result["results"][mode]={**outcome(pred,truth,n,t),"setup_seconds":setup};print(axis,rate,mode,result["results"][mode],flush=True)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--samples",type=Path,required=True);p.add_argument("--limit",type=int,default=128);a=p.parse_args()
    rows=[]
    for rate in (.002,.005):
        for i,axis in enumerate(("X","Z")):
            path=a.samples/f"parallel-shear8-64-full-cross2-{axis}-{rate}-0.0-3-{291901+i}.npz"
            rows.append(one(path,rate,axis,a.limit));a.out.write_text(json.dumps({"scope":"stronger default Tesseract split matched prefix; not full-panel tuning","rows":rows},indent=2)+"\n")
