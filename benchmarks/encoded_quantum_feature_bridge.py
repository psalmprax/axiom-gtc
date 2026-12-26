"""Reproduce the trained next-character model in a protected affine sector."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures
from axiom_gtc.encoded_quantum_features import EncodedQuantumFeatures
from quantum_next_token import data,softmax,metric

ROOT=Path(__file__).resolve().parents[1]
SEED=261227

def run(checkpoint):
    original=Path(checkpoint).read_bytes()
    receipt=json.loads(original)
    theta,w,b=map(np.asarray,receipt["arms"]["quantum"]["checkpoint"])
    sets,_=data();ctx,x,y=sets[2]
    rng=np.random.default_rng(SEED)
    ids=np.sort(rng.choice(len(x),32,replace=False))
    ctx,x,y=ctx[ids],x[ids],y[ids]
    q=QuantumFeatures();e=EncodedQuantumFeatures()
    t=time.perf_counter();features=q.features(x,theta);baseline_seconds=time.perf_counter()-t
    p=softmax(features@w+b)
    panels={}
    for weight in (0,1,2,3):
        t=time.perf_counter()
        values=np.array([e.features(row,theta,rng=rng,component_weight=weight) for row in x])
        seconds=time.perf_counter()-t
        pred=softmax(values@w+b)
        panels[str(weight)]={"component_weight_per_step":weight,"contexts":len(x),"steps_per_context":38,"data_component_error_pairs_injected":len(x)*38 if weight else 0,
            "feature_max_error":float(np.max(abs(values-features))),"probability_max_error":float(np.max(abs(pred-p))),"argmax_matches":int((pred.argmax(1)==p.argmax(1)).sum()),"metrics":metric(pred,y),"seconds":seconds}
    controls=[]
    for site in range(8):
        for kind in ("X","Z"):
            v=e.features(x[0],theta,logical_control=(site,kind))
            pred=softmax((v@w+b)[None,:])[0]
            controls.append({"site":site,"kind":kind,"max_probability_change":float(np.max(abs(pred-p[0])))})
    assert all(r["probability_max_error"]<2e-14 and r["argmax_matches"]==32 for r in panels.values())
    assert max(r["max_probability_change"] for r in controls)>1e-5
    files=["src/axiom_gtc/multi_css_sector.py","src/axiom_gtc/highrate_css64.py","src/axiom_gtc/encoded_quantum_features.py","src/axiom_gtc/quantum_next_token.py","benchmarks/encoded_quantum_feature_bridge.py"]
    return {"seed":SEED,"checkpoint_sha256":hashlib.sha256(original).hexdigest(),
      "source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
      "physical_allocated":64,"logical_encoded":12,"model_logical_active":8,"logical_state_bytes":4096*16,
      "test_context_ids":ctx.tolist(),"targets":int(y.sum()),"baseline":metric(p,y),"baseline_seconds":baseline_seconds,
      "panels":panels,"undetected_logical_controls":controls,
      "scope":"Actual trained model gates executed abstractly in the CSS logical sector. At each abstract gate, independent uniform masks of fixed weight per X and Z component are injected on allocated data, followed by ideal syndrome and bounded decoder. This deliberately conditions on correctable component weights; not physical gate noise, syndrome extraction, threshold, fault-tolerant logical gadget or a speed advantage."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.checkpoint),indent=2)+"\n")
