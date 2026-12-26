"""Matched real/complex and native/NumPy recovery paths on selected ten-site code."""
import argparse,hashlib,json,math,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures,QUBITS
from axiom_gtc.parity_ten_css64 import parity_ten_css64,TEN_TARGET_MASK
from axiom_gtc.batched_css_sector import BatchedCSSSector,NativeBatchParityDecoder
from axiom_gtc.real_batched_css_sector import RealBatchedCSSSector
from axiom_gtc.native_css_frame import NativeFrameCSSSector
from axiom_gtc.native_real_css_sector import NativeRealCSSSector
from axiom_gtc.native_physical_x7 import NativePhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from factorized_css_model import gates
from quantum_next_token import data,softmax,metric

ROOT=Path(__file__).resolve().parents[1]
SEED=261238

def specialized_plan(x,theta):
    for j in range(QUBITS):yield ("ry",np.pi*x[:,j]/2,(QUBITS-1-j,))
    for layer in range(2):
        for j in range(QUBITS):yield ("ry",theta[layer*QUBITS+j],(QUBITS-1-j,))
        for start in (layer%2,1-layer%2):
            for j in range(start,QUBITS-1,2):yield ("cx",None,(QUBITS-1-j,QUBITS-2-j))

def evolve(cls,code,decoder,plans,sp,errors):
    rows=len(plans[0][0]);q=cls(code,rows,tuple(range(8)));real=isinstance(q,RealBatchedCSSSector)
    try:
        for (u,sites),(kind,angle,which),(x,z) in zip(plans,sp,errors):
            assert sites==which
            if real:
                if kind=="ry":q.ry(angle,sites[0])
                else:q.cnot(*sites)
            else:q.logical(u,sites)
            if np.any(x) or np.any(z):
                q.pauli(x,z)
                if q.correct(decoder) is None:raise AssertionError("bounded recovery abstained")
        assert not np.any(q.fixed)
        return q.state.copy(),q.logical_state_bytes,getattr(q,"frame_payload_bytes",None)
    finally:
        if hasattr(q,"close"):q.close()

def run():
    code=parity_ten_css64();xdec=NativePhysicalX7(code,TEN_TARGET_MASK);zdec=NativePackedZML(code);decoder=NativeBatchParityDecoder(xdec,zdec)
    checkpoint=ROOT/'benchmarks/qtoken-alice-receipt.json';r=json.loads(checkpoint.read_text());theta,w,b=map(np.asarray,r["arms"]["quantum"]["checkpoint"])
    ctx,x,y=data()[0][2]
    rng=np.random.default_rng(SEED);ids=np.sort(rng.choice(len(x),32,replace=False));ctx,x,y=ctx[ids],x[ids],y[ids]
    ref=QuantumFeatures();expected=softmax(ref.features(x,theta)@w+b)
    split=[tuple(gates(row,theta)) for row in x];plans=[(np.stack([p[j][0] for p in split]),split[0][j][1]) for j in range(len(split[0]))];sp=tuple(specialized_plan(x,theta))
    classes={"complex_numpy":BatchedCSSSector,"real_numpy":RealBatchedCSSSector,"complex_native":NativeFrameCSSSector,"real_native":NativeRealCSSSector}
    labels=list(classes);panels={}
    for weight in (0,1,5):
        errors=[tuple(np.array([sum(1<<int(i) for i in rng.choice(64,wgt,replace=False)) if wgt else 0 for _ in x],np.uint64) for wgt in (weight,3 if weight else 0)) for _ in plans]
        times={a:[] for a in labels};maxerr=0.;peakprob=0.;storage={}
        for trial in range(3):
            values={}
            for arm in labels[trial:]+labels[:trial]:
                t=time.perf_counter();v,sz,fs=evolve(classes[arm],code,decoder,plans,sp,errors);times[arm].append(time.perf_counter()-t);values[arm]=v;storage[arm]={"logical_bytes":sz,"native_frame_payload_bytes":fs}
            for arm in labels[1:]:maxerr=max(maxerr,float(np.max(abs(values[arm]-values[labels[0]]))))
            v=values["real_native"];diag=(abs(v)**2)@ref.diagonal
            flips=np.stack([np.sum((v.conj()*v[:,p]).real,axis=1) for p in ref.flip],axis=1)
            pred=softmax(np.concatenate((diag,flips),axis=1)@w+b);peakprob=max(peakprob,float(np.max(abs(pred-expected))))
            assert np.all(pred.argmax(1)==expected.argmax(1)) and peakprob<2e-14 and maxerr<2e-14
        panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3 if weight else 0,"contexts":32,"abstract_gates_each":38,"recovery_rounds_per_arm_trial":1216 if weight else 0,"max_state_error":maxerr,"max_probability_error":peakprob,"argmax_matches":32,"times":times,"storage":storage,
            "speedup_vs_complex_numpy":{arm:statistics.median(times["complex_numpy"])/statistics.median(times[arm]) for arm in labels},
            "metric":metric(pred,y)}
    paths=["src/axiom_gtc/parity_ten_css64.py","src/axiom_gtc/native_physical_x7.py","src/axiom_gtc/native_css_frame.py","src/axiom_gtc/real_batched_css_sector.py","src/axiom_gtc/native_real_css_sector.py","src/axiom_gtc/batched_css_sector.py","benchmarks/native_real_css_model.py"]
    out={"target_mask":str(TEN_TARGET_MASK),"exact_masks":{k:[str(v) for v in getattr(code,k)] for k in ("sx","sz","lx","lz")},"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"contexts":ctx.tolist(),"baseline":metric(expected,y),"panels":panels,
      "scope":"Actual trained eight-active-logical circuit in selected ten-site 64-data/12-logical affine sector. Same physical errors, native physical minweight <=7 X and exact Z ML in every arm; compare complex/generic vs real-specialized gates and native atomic frame. Three cyclic-order trials include state/frame setup and outputs; common decoder construction and gate plan excluded. No truncation, complex gate promotes. Ideal syndrome only, conditioned physical X<=5/Z3, not gate extraction or physical hardware."}
    xdec.close();zdec.close();return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
