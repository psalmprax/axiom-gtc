"""Finite confinement, exact data/readout controls and actual noisy cycles."""
import argparse,json,time
from pathlib import Path
from random import Random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from axiom_gtc.d23_single_shot import confinement,BoundedShadow,adversarial,cycle
from benchmark_d23_symplectic import schedule,ARMS
from benchmark_r39_noise import PROFILES
from benchmark_correlated_detector_r18 import setup_arm

def one(args):
    arm,shadow_id,out=args;s=setup_arm("parallel-shear8-64-full-cross2",0)[0] if arm=="R18-full" else schedule(arm)
    start=time.monotonic();row={"arm":arm,"wires":s.max_wire,"data":s.n,"logical":s.code.k,"checks":s.obs_limit,
        "confinement":confinement(s,3)}
    shadow=BoundedShadow(s);row["adversarial"]=adversarial(shadow);row["seconds"]=time.monotonic()-start
    (out/f"confinement-{shadow_id}.json").write_text(json.dumps(row,indent=2)+"\n")
    print("confinement",arm,[x["kappa"] for x in row["confinement"]],row["adversarial"]["counts"],flush=True)
    return row

def trajectories(args):
    arm,ai,pi,repeats,n,out=args;s=schedule(arm);shadow=BoundedShadow(s);p=PROFILES[pi]
    rng=Random(450000+100*ai+10*pi+repeats);rows=[];start=time.monotonic()
    for i in range(n):
        x=z=0;abstains=0;gates=0;history=[]
        for t in range(4):
            x,z,valid,g=cycle(s,shadow,x,z,rng,p,repeats);abstains+=not valid;gates+=g
            r=shadow.ideal(x,z)
            history.append((int(r["resolved"]),int(bool(r["logical"])),r["residual_split_weight"] if r["resolved"] else -1,abstains,gates))
        rows.append(history)
    arr=np.array(rows,np.int16);f=out/f"cycles-{ai}-{pi}-{repeats}.npz";np.savez_compressed(f,records=arr)
    counts=[]
    for j in (0,3):
        q=arr[:,j,:];resolved=q[:,0].astype(bool)
        counts.append({"cycle":j+1,"shots":n,"unresolved":int((~resolved).sum()),"confirmed_logical":int(q[:,1].sum()),
            "residual_nonzero":int((q[:,2]>0).sum()),"any_decoder_abstain":int((q[:,3]>0).sum()),"mean_correction_gates":float(q[:,4].mean())})
    row={"arm":arm,"profile":p,"repeat_rounds":repeats,"shots":n,"seed":450000+100*ai+10*pi+repeats,
        "physical_resources_per_extraction":s.counts,"extraction_ticks":len(s.ticks),"counts":counts,
        "sample_file":f.name,"seconds":time.monotonic()-start}
    (out/f"cycles-{ai}-{pi}-{repeats}.json").write_text(json.dumps(row,indent=2)+"\n")
    print(arm,pi,repeats,counts[-1],flush=True);return row

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--shots",type=int,default=300)
    p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    jobs=[(arm,i,a.out) for i,arm in enumerate((*ARMS,"R18-full"))]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(one,jobs))
    jobs=[(arm,i,pi,repeats,a.shots,a.out) for i,arm in enumerate(ARMS) for pi in range(2) for repeats in (1,3)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(trajectories,jobs))
    (a.out/"single-shot-summary.json").write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
