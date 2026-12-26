"""Explicit storage-vs-resident-memory tradeoff on accepted packed models."""
import argparse,hashlib,json,time,statistics
from pathlib import Path
import torch
import hybrid_quantum_transformer as base
import geometric_packed_transformer as comp
from axiom_gtc.geometric_packed_linear import payload_bytes
from axiom_gtc.geometric_packed_loading import materialize_on_load

ROOT=Path(__file__).resolve().parents[1]
def run():
    r=json.loads((ROOT/'benchmarks/native-geometric-packed-transformer-receipt.json').read_text())
    _,val,test=base.data()[0];x,_,_=base.blocks(test);sample=torch.from_numpy(x[:base.BATCH])
    outputs={}
    for name in comp.MODELS:
        dense=comp.load(name);baseline=base.evaluate(dense,test);seconds,trials=comp.inference_time(dense,test);arms={}
        for arm,record in r['models'][name]['arms'].items():
            if not record['quality_gate_pass']:continue
            t=time.perf_counter();packed=comp.restore(record['checkpoint']);m=materialize_on_load(packed);load_seconds=time.perf_counter()-t
            with torch.no_grad():delta=float((packed(sample)-m(sample)).abs().max())
            metric=base.evaluate(m,test);timep,times=comp.inference_time(m,test)
            arms[arm]={"checkpoint":record['checkpoint'],"model_payload_bytes":payload_bytes(m),"on_disk_bytes":record['checkpoint']['total_bytes'],"load_and_expand_seconds":load_seconds,
                "test":metric,"test_nll_delta":metric['nll']-baseline['nll'],"max_logit_error_vs_packed":delta,"inference_seconds":timep,"inference_trials":times,"speedup_vs_original_dense":seconds/timep}
        outputs[name]={"baseline_test":baseline,"baseline_resident_payload_bytes":payload_bytes(dense),"baseline_seconds":seconds,"baseline_trials":trials,"arms":arms}
    paths=["src/axiom_gtc/geometric_packed_linear.py","src/axiom_gtc/geometric_packed_loading.py","benchmarks/geometric_packed_loading.py","benchmarks/geometric_packed_transformer.py"]
    return {"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"models":outputs,"scope":"Accepted previously evaluated packed checkpoints explicitly expanded once at load into full FP32 layers. Storage compression on disk only; resident FP32 payload equal to dense. Inference uses original BLAS backend; small timing differences are local, not reduced multiply count."}
if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
