"""Matched real trained-model simulation with exact inactive logical factors."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures,QUBITS
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.factorized_css_sector import FactorizedCSSSector
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder
from axiom_gtc.packed_z_ml import PackedZML,ParityPhysicalMLDecoder
from quantum_next_token import data,softmax,metric

ROOT=Path(__file__).resolve().parents[1]
SEED=261232

def gates(x,theta):
    def ry(t):
        c,s=np.cos(t/2),np.sin(t/2)
        return np.array([[c,-s],[s,c]],complex)
    cx=np.eye(4)[[0,3,2,1]]
    for j in range(QUBITS):yield ry(np.pi*x[j]/2),(QUBITS-1-j,)
    for layer in range(2):
        for j in range(QUBITS):yield ry(theta[layer*QUBITS+j]),(QUBITS-1-j,)
        for start in (layer%2,1-layer%2):
            for j in range(start,QUBITS-1,2):yield cx,(QUBITS-1-j,QUBITS-2-j)

def evolve(code,decoder,plans,errors,factorized):
    out=[]
    for plan,faults in zip(plans,errors):
        q=FactorizedCSSSector(code,tuple(range(8))) if factorized else MultiCSSSector(code)
        for (u,sites),(x,z) in zip(plan,faults):
            q.logical(u,sites)
            if x or z:
                q.pauli(x,z)
                syn=q.correct(decoder) if factorized else decoder.correct(q)
                if syn is None:raise AssertionError("bounded recovery abstained")
        if factorized:
            if q.active!=tuple(range(8)) or q.fixed_word:raise AssertionError("unexpected logical promotion/flip")
            out.append(q.state.copy())
        else:
            if np.any(q.state[256:]!=0):raise AssertionError("unexpected inactive population")
            out.append(q.state[:256].copy())
    return np.stack(out)

def run(mask,high_weight):
    code=parity_highrate_css64(mask);decoder=ParityPhysicalMLDecoder(BCHMultiCSSDecoder(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True),PackedZML(code))
    checkpoint=ROOT/'benchmarks/qtoken-alice-receipt.json';r=json.loads(checkpoint.read_text());theta,w,b=map(np.asarray,r["arms"]["quantum"]["checkpoint"])
    ctx,x,y=data()[0][2]
    rng=np.random.default_rng(SEED);ids=np.sort(rng.choice(len(x),32,replace=False));ctx,x,y=ctx[ids],x[ids],y[ids]
    ref=QuantumFeatures();raw=ref.state(x,theta);expected=softmax(ref.features(x,theta)@w+b)
    plans=[tuple(gates(row,theta)) for row in x];panels={}
    for weight in (0,1,high_weight):
        errors=[tuple((sum(1<<int(i) for i in rng.choice(64,weight,replace=False)),sum(1<<int(i) for i in rng.choice(64,3,replace=False))) if weight else (0,0) for _ in plan) for plan in plans]
        times={"dense":[],"factorized":[]};maxerr=0.;prob_err=0.
        for trial in range(3):
            values={}
            for arm in (("dense","factorized") if trial%2==0 else ("factorized","dense")):
                t=time.perf_counter();v=evolve(code,decoder,plans,errors,arm=="factorized");times[arm].append(time.perf_counter()-t);values[arm]=v
            maxerr=max(maxerr,float(np.max(abs(values["dense"]-values["factorized"]))))
            v=values["factorized"];diag=(abs(v)**2)@ref.diagonal
            flips=np.stack([np.sum((v.conj()*v[:,p]).real,axis=1) for p in ref.flip],axis=1)
            pred=softmax(np.concatenate((diag,flips),axis=1)@w+b);prob_err=max(prob_err,float(np.max(abs(pred-expected))))
            assert np.all(pred.argmax(1)==expected.argmax(1)) and prob_err<2e-14 and maxerr<2e-14
        panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3 if weight else 0,"contexts":32,"abstract_gates_each":38,"recovery_rounds_per_arm_trial":1216 if weight else 0,"max_state_error":maxerr,"max_probability_error":prob_err,"argmax_matches":32,"seconds":times,"median_speedup":statistics.median(times["dense"])/statistics.median(times["factorized"]),"test_metrics":metric(pred,y)}
    paths=["src/axiom_gtc/factorized_css_sector.py","src/axiom_gtc/multi_css_sector.py","src/axiom_gtc/bch_css_decoder.py","src/axiom_gtc/packed_z_ml.py","src/axiom_gtc/parity_highrate_css64.py","benchmarks/factorized_css_model.py"]
    return {"target_mask":str(mask),"exact_masks":{k:[str(v) for v in getattr(code,k)] for k in ("sx","sz","lx","lz")},"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"contexts":ctx.tolist(),"logical_state_bytes":{"dense":65536,"factorized":4096},"baseline":metric(expected,y),"panels":panels,
      "scope":"Actual 8-logical trained character circuit on 64 data/12 logical CSS; 4 unused logical sites provably computational basis factors. Same physical fixed-weight masks, ideal syndrome and identical decoder; 3 paired repeats incl state setup and outputs but exclude common decoder/plan construction. Exact promotion on gates touching unused sites; no truncation. No noisy extraction, hardware, or general 16x memory claim."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--target-mask",type=int,default=5123);p.add_argument("--high-weight",type=int,default=5);p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.target_mask,a.high_weight),indent=2)+"\n")
