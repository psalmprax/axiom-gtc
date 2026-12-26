"""Actual twelve-site native gate and fused-X7 matching benchmark."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.batched_css_sector import BatchedCSSSector,NativeBatchParityDecoder
from axiom_gtc.native_real_css_sector import NativeRealCSSSector
from axiom_gtc.native_real_gates import NativeRealGateCSSSector
from axiom_gtc.native_physical_x7 import NativePhysicalX7
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from factorized_css_model import gates
from native_real_css_model import specialized_plan,evolve
from quantum_next_token import data,softmax,metric

ROOT=Path(__file__).resolve().parents[1]
SEED=261239
def run():
    code=parity_twelve_css64();xold=NativePhysicalX7(code,TWELVE_TARGET_MASK);xnew=NativeFusedPhysicalX7(code,TWELVE_TARGET_MASK);z=NativePackedZML(code)
    d0=NativeBatchParityDecoder(xold,z);d1=NativeBatchParityDecoder(xnew,z)
    checkpoint=ROOT/'benchmarks/qtoken-alice-receipt.json';r=json.loads(checkpoint.read_text());theta,w,b=map(np.asarray,r["arms"]["quantum"]["checkpoint"])
    ctx,x,y=data()[0][2]
    rng=np.random.default_rng(SEED);ids=np.sort(rng.choice(len(x),32,replace=False));ctx,x,y=ctx[ids],x[ids],y[ids]
    ref=QuantumFeatures();expected=softmax(ref.features(x,theta)@w+b)
    split=[tuple(gates(row,theta)) for row in x];plans=[(np.stack([p[j][0] for p in split]),split[0][j][1]) for j in range(len(split[0]))];sp=tuple(specialized_plan(x,theta))
    arms={"complex_batch_reference":(BatchedCSSSector,d0),"prior_real_native":(NativeRealCSSSector,d0),"native_real_gates":(NativeRealGateCSSSector,d0),"native_gates_fused_X7":(NativeRealGateCSSSector,d1)}
    labels=list(arms);panels={}
    for weight in (0,1,5):
        errors=[tuple(np.array([sum(1<<int(i) for i in rng.choice(64,wgt,replace=False)) if wgt else 0 for _ in x],np.uint64) for wgt in (weight,3 if weight else 0)) for _ in plans]
        times={a:[] for a in labels};maxerr=0.;peakprob=0.;storage={}
        for trial in range(3):
            values={}
            for arm in labels[trial:]+labels[:trial]:
                cls,dec=arms[arm];t=time.perf_counter();v,sz,fs=evolve(cls,code,dec,plans,sp,errors);times[arm].append(time.perf_counter()-t);values[arm]=v;storage[arm]={"logical_bytes":sz,"native_frame_payload_bytes":fs}
            for arm in labels[1:]:maxerr=max(maxerr,float(np.max(abs(values[arm]-values[labels[0]]))))
            v=values["native_gates_fused_X7"];diag=(abs(v)**2)@ref.diagonal
            flips=np.stack([np.sum((v.conj()*v[:,p]).real,axis=1) for p in ref.flip],axis=1)
            pred=softmax(np.concatenate((diag,flips),axis=1)@w+b);peakprob=max(peakprob,float(np.max(abs(pred-expected))))
            assert np.all(pred.argmax(1)==expected.argmax(1)) and peakprob<2e-14 and maxerr<2e-14
        panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3 if weight else 0,"contexts":32,"abstract_gates_each":38,"recovery_rounds_per_arm_trial":1216 if weight else 0,"max_state_error":maxerr,"max_probability_error":peakprob,"argmax_matches":32,"times":times,"storage":storage,
            "speedup_vs_prior_real_native":{arm:statistics.median(times["prior_real_native"])/statistics.median(times[arm]) for arm in labels},"metric":metric(pred,y)}
    xpanel={}
    for weight in (0,5,7,10):
        masks=[sum(1<<int(i) for i in rng.choice(64,weight,replace=False)) for _ in range(512)]
        syn=np.array([code.syndrome(m,0)[0] for m in masks],np.uint64);times={"old":[],"fused":[]}
        for trial in range(5):
            answers={}
            for name,d in (("old",xold),("fused",xnew)) if trial%2==0 else (("fused",xnew),("old",xold)):
                t=time.perf_counter();answers[name]=d.decode_x_batch(syn);times[name].append(time.perf_counter()-t)
            np.testing.assert_array_equal(answers["old"][0],answers["fused"][0]);np.testing.assert_array_equal(answers["old"][1],answers["fused"][1])
        a,v=answers["fused"];fail=sum(code.logical_masks(m^int(q),0)!=(0,0) for m,q,ok in zip(masks,a,v) if ok)
        if weight<=5:assert v.all() and fail==0
        if weight==7:assert v.all()
        xpanel[str(weight)]={"queries":512,"admitted":int(v.sum()),"residual_logical_failures":int(fail),"times":times,"speedup":statistics.median(times["old"])/statistics.median(times["fused"])}
    paths=["src/axiom_gtc/parity_twelve_css64.py","src/axiom_gtc/native_fused_x7.py","src/axiom_gtc/native_physical_x7.py","src/axiom_gtc/native_real_gates.py","src/axiom_gtc/native_real_css_sector.py","benchmarks/native_real_gate_model.py"]
    out={"target_mask":str(TWELVE_TARGET_MASK),"exact_masks":{k:[str(v) for v in getattr(code,k)] for k in ("sx","sz","lx","lz")},"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"contexts":ctx.tolist(),"z_failure_units":z.failure_units,"baseline":metric(expected,y),"panels":panels,"matched_X7_queries":xpanel,
      "scope":"Actual selected twelve-site 64-data/12-logical affine sector. Identical fault patterns and X7/Z4 decoder decisions per matched comparison; prior real/native vs in-place native real gates and fused X7. Three cyclic-order model trials including frame/state setup; shared decoder setup excluded. Physical weight<=5 guaranteed; weight7 query admissions not universal logical success. No physical extraction, hardware or general state speed claim."}
    xold.close();xnew.close();z.close();return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
