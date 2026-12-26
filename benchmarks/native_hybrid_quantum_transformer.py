"""Re-run the same transformer protocol with an opt-in native CPU quantum FFN."""
import argparse,hashlib,json,math,resource,statistics,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import hybrid_quantum_transformer as base
from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
from axiom_gtc.native_torch_quantum_features import use_native_feature_backend
from axiom_gtc.native_qfeat8 import NATIVE_LIBRARY

ROOT=Path(__file__).resolve().parents[1]
def native_factory(mode):
    model=HybridQuantumTransformer(mode)
    if mode=="hybrid":use_native_feature_backend(model)
    return model

def load_model(cp,native):
    model=native_factory("hybrid") if native else HybridQuantumTransformer("hybrid")
    with np.load(ROOT/cp["path"]) as data:model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return model

def matched_steps(cp,parts):
    x,y,valid=base.blocks(parts[2]);x=torch.from_numpy(x[:base.BATCH]);y=torch.from_numpy(y[:base.BATCH]);valid=torch.from_numpy(valid[:base.BATCH])
    models={"torch":load_model(cp,False),"native":load_model(cp,True)}
    times={k:{"forward":[],"forward_backward":[]} for k in models};err=0.;gerr=0.
    for i in range(5):
        results={}
        for k in (("torch","native") if i%2==0 else ("native","torch")):
            m=models[k];m.eval()
            t=time.perf_counter()
            with torch.no_grad():logits=m(x)
            times[k]["forward"].append(time.perf_counter()-t)
            m.zero_grad(set_to_none=True)
            t=time.perf_counter();logits2=m(x);loss=F.cross_entropy(logits2[valid],y[valid]);loss.backward();times[k]["forward_backward"].append(time.perf_counter()-t)
            results[k]=(logits.detach().clone(),[p.grad.detach().clone() for p in m.parameters()])
        a,b=results["torch"],results["native"]
        err=max(err,float((a[0]-b[0]).abs().max()));gerr=max(gerr,max(float((v-w).abs().max()) for v,w in zip(a[1],b[1])))
    assert err<2e-5 and gerr<2e-5
    return {"trials":times,"logit_max_error":err,"parameter_gradient_max_error":gerr,
      "forward_speedup":statistics.median(times["torch"]["forward"])/statistics.median(times["native"]["forward"]),
      "forward_backward_speedup":statistics.median(times["torch"]["forward_backward"])/statistics.median(times["native"]["forward_backward"])}

def run(outdir,seed):
    parts,meta=base.data();base.HybridQuantumTransformer=native_factory
    hy=base.fit("hybrid",parts,outdir,seed)
    cl=base.fit("classical",parts,outdir,seed,hy["matched"]["training_seconds"])
    assert hy["matched_batch_start_sha256"]==cl["matched_batch_start_sha256"]
    steps=matched_steps(hy["matched"]["checkpoint"],parts)
    files=["src/axiom_gtc/hybrid_quantum_transformer.py","src/axiom_gtc/native_torch_quantum_features.py","src/axiom_gtc/native_qfeat8.py","benchmarks/hybrid_quantum_transformer.py","benchmarks/native_hybrid_quantum_transformer.py"]
    return {"seed":seed,"data":meta,"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},"native_binary_sha256":hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),"native_hybrid":hy,"classical":cl,"matched_steps":steps,"whole_process_peak_RSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      "scope":"Actual two-block causal transformer, same data, optimizer, random batches and validation protocol as original Torch pilot. Native CPU double feature/gradient bridge returns FP32 to model. Two arms serial in one process, timings active optimizer wall, setup/validation separately. Matched checkpoint forward/back test uses identical FP32 learned weights. Not physical quantum training or large language model."}

if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir",required=True);p.add_argument("--seed",type=int,default=base.SEED);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(Path(a.checkpoint_dir).resolve(),a.seed),indent=2)+"\n")
