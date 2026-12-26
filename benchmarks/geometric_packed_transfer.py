"""Frozen compression policies transferred to other trained checkpoints."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
import hybrid_quantum_transformer as base
from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer
from axiom_gtc.geometric_packed_linear import pack_model,payload_bytes

ROOT=Path(__file__).resolve().parents[1]
def run():
    _,val,test=base.data()[0]
    prior=json.loads((ROOT/'benchmarks/native-geometric-packed-transformer-receipt.json').read_text())
    cases=[("classical_other","benchmarks/data/qtransformer-native/classical-wall-seed261226.npz",lambda:HybridQuantumTransformer("classical"),"classical_wall",("orthogonal","fixed8_direct","fixed8_orthogonal")),
           ("sparse_other_seed","benchmarks/data/qtransformer-sparse-second/hybrid-matched-seed261227.npz",lambda:sparse_quantum_transformer("hybrid"),"sparse_hybrid",("orthogonal","fixed8_direct","fixed8_orthogonal"))]
    out={}
    for name,p,factory,modelkey,arms in cases:
        m=factory()
        with np.load(ROOT/p) as data:m.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
        v=base.evaluate(m,val);t=base.evaluate(m,test);basebytes=payload_bytes(m);results={}
        for arm in arms:
            cfg=prior['models'][modelkey]['arms'][arm]['config'];packed=pack_model(m,cfg);pv=base.evaluate(packed,val);pt=base.evaluate(packed,test)
            results[arm]={"config":cfg,"validation_delta":pv["nll"]-v["nll"],"test_delta":pt["nll"]-t["nll"],"quality_gate_pass":pv["nll"]-v["nll"]<=.005 and pt["nll"]-t["nll"]<=.005,"payload_reduction":1-payload_bytes(packed)/basebytes}
        out[name]={"checkpoint":p,"checkpoint_sha256":hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),"baseline_validation":v,"baseline_test":t,"arms":results}
    return {"models":out,"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ("src/axiom_gtc/geometric_packed_linear.py","benchmarks/geometric_packed_transfer.py")},
        "scope":"No rank/bit retuning; same policies on different trained checkpoints of the same architectures/corpus. This tests checkpoint transfer, not independent corpus generalization."}
if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
