"""Predeclared sparse-anchor variant on the same transformer protocol."""
import argparse,hashlib,json,resource
from pathlib import Path
import torch
import hybrid_quantum_transformer as base
from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer

ROOT=Path(__file__).resolve().parents[1]
def run(outdir,seed):
    parts,meta=base.data();base.HybridQuantumTransformer=sparse_quantum_transformer
    hy=base.fit("hybrid",parts,outdir,seed)
    cl=base.fit("classical",parts,outdir,seed,hy["matched"]["training_seconds"])
    assert hy["matched_batch_start_sha256"]==cl["matched_batch_start_sha256"]
    paths=["src/axiom_gtc/sparse_causal_quantum_ffn.py","src/axiom_gtc/native_torch_quantum_features.py","src/axiom_gtc/hybrid_quantum_transformer.py","benchmarks/hybrid_quantum_transformer.py","benchmarks/sparse_causal_qtransformer.py"]
    return {"seed":seed,"data":meta,"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"hybrid":hy,"classical":cl,"anchor_spacing":4,"quantum_evaluations_per_context":6,"whole_process_peak_RSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      "scope":"Exploratory predeclared one-quantum-anchor-per-four-token variant, shared local projection/output. Same 600 updates and pinned splits, same batches, classical matched last FFN11 extended to equal active training wall. Native first-order CPU circuit. Test metrics are pilot reused corpus, not independent final unseen benchmark."}

if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir",required=True);p.add_argument("--seed",type=int,default=base.SEED);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(Path(a.checkpoint_dir).resolve(),a.seed),indent=2)+"\n")
