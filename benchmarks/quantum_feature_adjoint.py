"""Matched quantum training, exact reverse sweep versus parameter shift."""
import argparse,hashlib,json,time,statistics
from pathlib import Path
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures
from axiom_gtc.quantum_feature_adjoint import AdjointQuantumFeatures
import quantum_next_token as base

ROOT=Path(__file__).resolve().parents[1]
def run():
    sets,_=base.data()
    _,x,y=sets[0]
    rng=np.random.default_rng(261228)
    theta=rng.normal(size=16);up=rng.normal(size=(len(x),23))/len(x)
    timings={};grads={}
    for name,q in (("parameter_shift",QuantumFeatures()),("adjoint",AdjointQuantumFeatures())):
        trial=[]
        for _ in range(5):
            t=time.perf_counter();g=q.shift_gradient(x,theta,up);trial.append(time.perf_counter()-t)
        timings[name]=trial;grads[name]=g
    diff=float(np.max(abs(grads['parameter_shift']-grads['adjoint'])))
    assert diff<1e-12
    # Matched rerun at 24 steps with same initialization, split, Adam, and
    # validation checkpoint selection; no held-out hyperparameter selection.
    initial_class=base.QuantumFeatures
    start=time.perf_counter();shift=base.train('quantum',sets,base.SEED);shift_wall=time.perf_counter()-start
    base.QuantumFeatures=AdjointQuantumFeatures
    start=time.perf_counter();adj=base.train('quantum',sets,base.SEED);adj_wall=time.perf_counter()-start
    checkpoint_error=max(float(np.max(abs(np.asarray(a)-np.asarray(b)))) for a,b in zip(shift['checkpoint'],adj['checkpoint']))
    assert checkpoint_error<1e-10
    assert abs(shift['test']['nll']-adj['test']['nll'])<1e-12
    # Predeclared longer optimization, same 192 updates as extended MLP.
    base.EPOCHS=192
    start=time.perf_counter();extended=base.train('quantum',sets,base.SEED);extended_wall=time.perf_counter()-start
    base.QuantumFeatures=initial_class
    files=["src/axiom_gtc/quantum_next_token.py","src/axiom_gtc/quantum_feature_adjoint.py","benchmarks/quantum_feature_adjoint.py","benchmarks/quantum_next_token.py"]
    return {"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
      "gradient_max_error":diff,"gradient_trial_seconds":timings,
      "gradient_median_speedup":statistics.median(timings['parameter_shift'])/statistics.median(timings['adjoint']),
      "matched_checkpoint_max_error":checkpoint_error,"matched_training":{"parameter_shift":shift,"adjoint":adj,"wall_seconds":[shift_wall,adj_wall],"train_speedup":shift['train_seconds']/adj['train_seconds']},
      "extended_quantum_192_updates":extended,"extended_wall_seconds":extended_wall,
      "scope":"Real simulated RY/CNOT circuit, exact reverse-mode gradient against existing parameter shift. Same 24 updates, initial parameters, train/validation/test data. Extended 192 quantum updates against previously defined extended MLP. Not real-hardware training or a quantum advantage."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
