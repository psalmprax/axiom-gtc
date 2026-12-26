"""Matched trained-model gate/recovery replay with two native decoders."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder
from axiom_gtc.packed_z_ml import PackedZML,ParityPhysicalMLDecoder
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.native_parity_ml import NativeParityMLDecoder
from axiom_gtc.batched_css_sector import BatchedCSSSector,NativeBatchParityDecoder
from factorized_css_model import gates,evolve
from quantum_next_token import data,softmax,metric

ROOT=Path(__file__).resolve().parents[1]
SEED=261235

def batch_evolve(code,decoder,plans,errors):
    q=BatchedCSSSector(code,len(plans[0][0]),tuple(range(8)))
    for (u,sites),(x,z) in zip(plans,errors):
        q.logical(u,sites)
        if np.any(x) or np.any(z):
            q.pauli(x,z)
            if q.correct(decoder) is None:raise AssertionError("bounded batch recovery abstained")
    if np.any(q.fixed):raise AssertionError("unexpected fixed logical population")
    return q.state.copy()

def run(mask,high_weight):
    code=parity_highrate_css64(mask);t=time.perf_counter();z=PackedZML(code);py_setup=time.perf_counter()-t
    t=time.perf_counter();nz=NativePackedZML(code);native_setup=time.perf_counter()-t
    np.testing.assert_array_equal(z._table,nz.table_masks());assert z.failure_units==nz.failure_units
    py=ParityPhysicalMLDecoder(BCHMultiCSSDecoder(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True),z)
    nx=NativeBCHX(code,spectator_x_mask=mask,hybrid_radius=2,physical_min_weight=True)
    scalar=NativeParityMLDecoder(nx,nz);batch=NativeBatchParityDecoder(nx,nz);batch_py_z=NativeBatchParityDecoder(nx,z)
    checkpoint=ROOT/'benchmarks/qtoken-alice-receipt.json';r=json.loads(checkpoint.read_text());theta,w,b=map(np.asarray,r["arms"]["quantum"]["checkpoint"])
    ctx,x,y=data()[0][2]
    rng=np.random.default_rng(SEED);ids=np.sort(rng.choice(len(x),32,replace=False));ctx,x,y=ctx[ids],x[ids],y[ids]
    ref=QuantumFeatures();expected=softmax(ref.features(x,theta)@w+b)
    plans=[tuple(gates(row,theta)) for row in x]
    batch_plans=[(np.stack([p[j][0] for p in plans]),plans[0][j][1]) for j in range(len(plans[0]))]
    assert all(p[j][1]==sites for j,(_,sites) in enumerate(batch_plans) for p in plans)
    panels={};labels=("dense_python","factorized_scalar_native","factorized_batch_native","factorized_batch_native_x_python_z")
    for weight in (0,1,high_weight):
        errors=[tuple((sum(1<<int(i) for i in rng.choice(64,weight,replace=False)),sum(1<<int(i) for i in rng.choice(64,3,replace=False))) if weight else (0,0) for _ in plan) for plan in plans]
        batch_errors=[tuple(np.array([e[j][axis] for e in errors],np.uint64) for axis in (0,1)) for j in range(len(plans[0]))]
        checks=0
        for xx,zz in batch_errors:
            syn=np.array([code.syndrome(int(a),int(b)) for a,b in zip(xx,zz)],np.uint64)
            xs,zs,valid=batch.representative_batch(syn[:,0],syn[:,1])
            for i,(a,b1) in enumerate(zip(syn[:,0],syn[:,1])):
                rep=py.representative((int(a),int(b1)));assert rep is not None and valid[i] and rep==(int(xs[i]),int(zs[i]))
                checks+=1
        times={a:[] for a in labels};maxerr=0.;prob_err=0.
        for trial in range(3):
            values={}
            for arm in labels[trial:]+labels[:trial]:
                t=time.perf_counter()
                if arm.startswith("factorized_batch"):
                    v=batch_evolve(code,batch if arm=="factorized_batch_native" else batch_py_z,batch_plans,batch_errors)
                else:v=evolve(code,scalar if arm=="factorized_scalar_native" else py,plans,errors,arm!="dense_python")
                times[arm].append(time.perf_counter()-t);values[arm]=v
            for arm in labels[1:]:maxerr=max(maxerr,float(np.max(abs(values[arm]-values[labels[0]]))))
            v=values["factorized_batch_native"];diag=(abs(v)**2)@ref.diagonal
            flips=np.stack([np.sum((v.conj()*v[:,p]).real,axis=1) for p in ref.flip],axis=1)
            pred=softmax(np.concatenate((diag,flips),axis=1)@w+b);prob_err=max(prob_err,float(np.max(abs(pred-expected))))
            assert np.all(pred.argmax(1)==expected.argmax(1)) and prob_err<2e-14 and maxerr<2e-14
        panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3 if weight else 0,"contexts":32,"abstract_gates_each":38,"exact_representative_checks":checks,"recovery_rounds_per_arm_trial":1216 if weight else 0,"max_state_error":maxerr,"max_probability_error":prob_err,"argmax_matches":32,"seconds":times,"median_combined_speedup":statistics.median(times["dense_python"])/statistics.median(times["factorized_batch_native"]),"median_batch_only_speedup":statistics.median(times["factorized_scalar_native"])/statistics.median(times["factorized_batch_native"]),"native_z_vs_vectorized_python_z_speedup":statistics.median(times["factorized_batch_native_x_python_z"])/statistics.median(times["factorized_batch_native"]),"test_metrics":metric(pred,y)}
    paths=["src/axiom_gtc/batched_css_sector.py","src/axiom_gtc/native_zml32.py","src/axiom_gtc/native_bchx.py","src/axiom_gtc/factorized_css_sector.py","src/axiom_gtc/parity_highrate_css64.py","src/axiom_gtc/packed_z_ml.py","benchmarks/batched_native_css_model.py","benchmarks/factorized_css_model.py"]
    out={"mask":str(mask),"exact_masks":{k:[str(v) for v in getattr(code,k)] for k in ("sx","sz","lx","lz")},"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"contexts":ctx.tolist(),"z_failure_units":z.failure_units,"python_z_table_bytes":z.retained_table_bytes,"native_z_table_bytes":nz.retained_table_bytes,"z_setup_seconds":[py_setup,native_setup],"baseline":metric(expected,y),"panels":panels,
      "scope":"Actual trained eight-logical model on 64 data/12 logical CSS. Same physical fault masks and exact native/Python X/Z decisions; batch independent 32 contexts. Three cyclic-order repeats incl state setup/output, shared decoder/plan construction excluded. Per-state storage 4096 vs 65536 bytes, not RSS. Ideal syndrome and conditioned physical data error weights, not physical gate noise or hardware."}
    nx.close();nz.close();return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--target-mask",type=int,default=528411);p.add_argument("--high-weight",type=int,default=5);p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.target_mask,a.high_weight),indent=2)+"\n")
