"""Matched exact feature/gradient benchmark for hybrid-model block."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.quantum_feature_joint_adjoint import JointAdjointQuantumFeatures
from axiom_gtc.native_qfeat8 import NativeQuantumFeatures,NATIVE_LIBRARY

ROOT=Path(__file__).resolve().parents[1]
def run():
    rng=np.random.default_rng(20261226);py=JointAdjointQuantumFeatures();na=NativeQuantumFeatures();panels={}
    for n in (64,256,512,1024):
        x=rng.normal(size=(n,8));theta=rng.normal(size=16);u=rng.normal(size=(n,23))/n
        vals={};times={arm:{"forward":[],"backward":[]} for arm in ("python","native")}
        for trial in range(5):
            for arm,q in (("python",py),("native",na)) if trial%2==0 else (("native",na),("python",py)):
                t=time.perf_counter();f=q.features(x,theta);times[arm]["forward"].append(time.perf_counter()-t)
                t=time.perf_counter();dx,dt=q.joint_gradient(x,theta,u);times[arm]["backward"].append(time.perf_counter()-t)
                vals[arm]=(f,dx,dt)
            for a,b in zip(vals["python"],vals["native"]):np.testing.assert_allclose(a,b,rtol=0,atol=2e-13)
        panels[str(n)]={"rows":n,"times":times,"max_errors":[float(np.max(abs(a-b))) for a,b in zip(vals["python"],vals["native"])],
          "forward_speedup":statistics.median(times["python"]["forward"])/statistics.median(times["native"]["forward"]),
          "joint_backward_speedup":statistics.median(times["python"]["backward"])/statistics.median(times["native"]["backward"]),
          "forward_backward_speedup":(statistics.median(times["python"]["forward"])+statistics.median(times["python"]["backward"]))/(statistics.median(times["native"]["forward"])+statistics.median(times["native"]["backward"]))}
    paths=["src/axiom_gtc/quantum_next_token.py","src/axiom_gtc/quantum_feature_joint_adjoint.py","src/axiom_gtc/native_qfeat8.py","native/qfeat8/qfeat8.c","native/qfeat8/build.sh","benchmarks/native_qfeat8.py"]
    return {"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"native_binary_sha256":hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),"native_binary_bytes":NATIVE_LIBRARY.stat().st_size,"panels":panels,
      "scope":"Exact ideal real amplitude RY/CNOT forward and input/gate-weight adjoint, double precision, matched random inputs and upstream gradients. Native merges commuting initial RY rotations; reference uses original state preparation. Five alternating repeats include output arrays, shared setup excluded; CPU simulator, not hardware or whole-model training."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
