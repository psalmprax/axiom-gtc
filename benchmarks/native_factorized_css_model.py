"""Matched dense/Python vs factorized/Python vs factorized/native model replay."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder
from axiom_gtc.packed_z_ml import PackedZML,ParityPhysicalMLDecoder
from axiom_gtc.native_bchx import NativeBCHX,NATIVE_LIBRARY
from axiom_gtc.native_parity_ml import NativeParityMLDecoder
from factorized_css_model import gates,evolve
from quantum_next_token import data,softmax,metric

ROOT=Path(__file__).resolve().parents[1]
SEED=261233

def run(mask,high_weight):
    code=parity_highrate_css64(mask)
    z=PackedZML(code)
    py=ParityPhysicalMLDecoder(BCHMultiCSSDecoder(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True),z)
    native_x=NativeBCHX(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True)
    native=NativeParityMLDecoder(native_x,z)
    checkpoint=ROOT/'benchmarks/qtoken-alice-receipt.json';r=json.loads(checkpoint.read_text());theta,w,b=map(np.asarray,r["arms"]["quantum"]["checkpoint"])
    ctx,x,y=data()[0][2]
    rng=np.random.default_rng(SEED);ids=np.sort(rng.choice(len(x),32,replace=False));ctx,x,y=ctx[ids],x[ids],y[ids]
    ref=QuantumFeatures();expected=softmax(ref.features(x,theta)@w+b)
    plans=[tuple(gates(row,theta)) for row in x];panels={}
    labels=("dense_python","factorized_python","factorized_native")
    for weight in (0,1,high_weight):
        errors=[tuple((sum(1<<int(i) for i in rng.choice(64,weight,replace=False)),sum(1<<int(i) for i in rng.choice(64,3,replace=False))) if weight else (0,0) for _ in plan) for plan in plans]
        # Verify exact native representatives on every injected syndrome before timing.
        checks=0
        for faults in errors:
            for xerr,zerr in faults:
                if xerr or zerr:
                    syn=code.syndrome(xerr,zerr)
                    assert py.representative(syn)==native.representative(syn)
                    checks+=1
        times={a:[] for a in labels};maxerr=0.;prob_err=0.
        for trial in range(3):
            values={}
            for arm in labels[trial:]+labels[:trial]:
                t=time.perf_counter();v=evolve(code,native if arm=="factorized_native" else py,plans,errors,arm!="dense_python");times[arm].append(time.perf_counter()-t);values[arm]=v
            for arm in labels[1:]:maxerr=max(maxerr,float(np.max(abs(values[arm]-values[labels[0]]))))
            v=values["factorized_native"];diag=(abs(v)**2)@ref.diagonal
            flips=np.stack([np.sum((v.conj()*v[:,p]).real,axis=1) for p in ref.flip],axis=1)
            pred=softmax(np.concatenate((diag,flips),axis=1)@w+b);prob_err=max(prob_err,float(np.max(abs(pred-expected))))
            assert np.all(pred.argmax(1)==expected.argmax(1)) and prob_err<2e-14 and maxerr<2e-14
        panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3 if weight else 0,"contexts":32,"abstract_gates_each":38,"exact_native_representative_checks":checks,"recovery_rounds_per_arm_trial":1216 if weight else 0,"max_state_error":maxerr,"max_probability_error":prob_err,"argmax_matches":32,"seconds":times,"median_combined_speedup":statistics.median(times["dense_python"])/statistics.median(times["factorized_native"]),"median_native_only_speedup":statistics.median(times["factorized_python"])/statistics.median(times["factorized_native"]),"test_metrics":metric(pred,y)}
    paths=["src/axiom_gtc/factorized_css_sector.py","src/axiom_gtc/multi_css_sector.py","src/axiom_gtc/native_bchx.py","src/axiom_gtc/native_parity_ml.py","src/axiom_gtc/bch_css_decoder.py","src/axiom_gtc/packed_z_ml.py","src/axiom_gtc/parity_highrate_css64.py","benchmarks/factorized_css_model.py","benchmarks/native_factorized_css_model.py"]
    out={"target_mask":str(mask),"exact_masks":{k:[str(v) for v in getattr(code,k)] for k in ("sx","sz","lx","lz")},"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"native_library_sha256":hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),"native_context_bytes":native_x.context_bytes,"packed_z_table_bytes":z.retained_table_bytes,"contexts":ctx.tolist(),"logical_state_bytes":{"dense":65536,"factorized":4096},"baseline":metric(expected,y),"panels":panels,
      "scope":"Actual trained eight-logical character circuit on 64 data/12 logical CSS. Identical fault patterns and exact Python/native X representatives, shared Z ML. Three cyclic-order repeats incl state setup/output, exclude common decoder/plan construction. Exact logical basis factor compression; Linux native backend. Ideal syndrome and conditioned physical data error weights, not physical gate noise or hardware."}
    native_x.close()
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--target-mask",type=int,default=5123);p.add_argument("--high-weight",type=int,default=5);p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.target_mask,a.high_weight),indent=2)+"\n")
