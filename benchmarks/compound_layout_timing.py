"""Matched native-hybrid timing and explicit linear MAC ledger for rank+packing."""
import argparse,hashlib,json
from pathlib import Path
import torch
from torch import nn
import hybrid_quantum_transformer as base
import geometric_packed_transformer as packbench
import compound_geometric_compression as cp
from axiom_gtc.geometric_packed_loading import materialize_on_load
from axiom_gtc.geometric_attention_padding import enable_padded_geometry
from axiom_gtc.native_torch_quantum_features import use_native_feature_backend
from axiom_gtc.geometric_packed_linear import payload_bytes

ROOT=Path(__file__).resolve().parents[1]
def run():
    _,_,test=base.data()[0]
    r=json.loads((ROOT/'benchmarks/compound-geometric-compression-receipt.json').read_text())
    c=r['arms']['fixed8_orthogonal']['checkpoint']
    dense=use_native_feature_backend(cp.load('benchmarks/data/qtransformer-checkpoints/hybrid-matched-seed261226.npz'))
    direct=use_native_feature_backend(materialize_on_load(cp.restore(c)))
    padded=use_native_feature_backend(enable_padded_geometry(materialize_on_load(cp.restore(c))))
    models={"dense_native":dense,"rank_packed_on_load_direct":direct,"rank_packed_on_load_padded":padded}
    x,_,_=base.blocks(test);sample=torch.from_numpy(x[:base.BATCH])
    with torch.no_grad():diff=float((direct(sample)-padded(sample)).abs().max())
    assert diff<1e-5
    out={}
    for name,m in models.items():
        seconds,trials=packbench.inference_time(m,test);metric=base.evaluate(m,test)
        mac=sum(z.in_features*z.out_features for z in m.modules() if isinstance(z,nn.Linear))
        out[name]={"test":metric,"seconds":seconds,"trials":trials,"linear_MAC_per_token":mac,"resident_payload_bytes":payload_bytes(m)}
    for v in out.values():v["speedup_vs_dense_native"]=out["dense_native"]["seconds"]/v["seconds"]
    paths=["src/axiom_gtc/geometric_attention_padding.py","src/axiom_gtc/geometric_transformer_compression.py","src/axiom_gtc/geometric_packed_loading.py","benchmarks/compound_geometric_compression.py","benchmarks/compound_layout_timing.py"]
    return {"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"checkpoint":c,"direct_padded_max_logit_error":diff,"models":out,
       "scope":"Actual selected hybrid compound checkpoint, expands only rank factor weights, direct vs zero-padded exact score layout with identical native feature backend. MAC ledger for nn.Linear multiplications only; excludes attention score/value products, embeddings, circuit simulation, nonlinearities and runtime overhead. Latency full held-out blocks, no claim of general compute or quality advantage."}
if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+"\n")
