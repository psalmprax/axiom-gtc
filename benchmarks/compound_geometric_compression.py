"""Combine actual fine-tuned rank factors with fixed 8-bit geometric packing."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import hybrid_quantum_transformer as base
import geometric_packed_transformer as packbench
from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
from axiom_gtc.geometric_transformer_compression import apply_plan
from axiom_gtc.geometric_attention_padding import enable_padded_geometry
from axiom_gtc.geometric_packed_linear import pack_model,selected_linears,payload_bytes
from axiom_gtc.geometric_packed_loading import materialize_on_load
from axiom_gtc.native_torch_quantum_features import use_native_feature_backend

ROOT=Path(__file__).resolve().parents[1]
def load(path,plan=None):
    m=HybridQuantumTransformer("hybrid")
    if plan is not None:apply_plan(m,plan,initialize=False)
    with np.load(ROOT/path) as data:m.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return m.eval()
def save(m,plan,config,name,outdir):
    outdir.mkdir(parents=True,exist_ok=True);p=outdir/(name+".npz");j=outdir/(name+".json")
    np.savez_compressed(p,**{k:v.detach().cpu().numpy() for k,v in m.state_dict().items()})
    j.write_text(json.dumps({"mode":"hybrid","plan":plan,"config":config},sort_keys=True,separators=(",",":"))+"\n")
    return {"path":str(p.relative_to(ROOT)),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size,"metadata_path":str(j.relative_to(ROOT)),"metadata_sha256":hashlib.sha256(j.read_bytes()).hexdigest(),"metadata_bytes":j.stat().st_size,"total_bytes":p.stat().st_size+j.stat().st_size}
def restore(cp):
    j=json.loads((ROOT/cp["metadata_path"]).read_text());m=HybridQuantumTransformer(j["mode"]);apply_plan(m,j["plan"],initialize=False);m=pack_model(m,j["config"])
    with np.load(ROOT/cp["path"]) as data:m.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return m.eval()
def run(outdir):
    parts,_=base.data();_,val,test=parts
    r=json.loads((ROOT/"benchmarks/geometric-transformer-compression-receipt.json").read_text())["results"]["hybrid"]
    chosen=r["methods"]["geometry"]["selected_checkpoint"];plan=chosen["plan"];original=r["original_checkpoint"]["path"]
    continued="benchmarks/data/geometric-compression-checkpoints/hybrid-dense-continued.npz"
    dense=use_native_feature_backend(load(original));dense_cont=use_native_feature_backend(load(continued))
    rank=load(chosen["path"],plan);rank_opt=use_native_feature_backend(enable_padded_geometry(load(chosen["path"],plan)))
    def eval_m(m):
        v=base.evaluate(m,val);t=base.evaluate(m,test);s,tr=packbench.inference_time(m,test)
        return {"validation":v,"test":t,"seconds":s,"trials":tr,"resident_payload_bytes":payload_bytes(m)}
    baselines={"frozen_dense_native":eval_m(dense),"continued_dense_native":eval_m(dense_cont),"rank_torch":eval_m(rank),"rank_padded_native":eval_m(rank_opt)}
    x,_,_=base.blocks(test);sample=torch.from_numpy(x[:base.BATCH])
    out={}
    for rotation in (False,True):
        name="fixed8_orthogonal" if rotation else "fixed8_direct";config={n:{"bits":8,"group_size":32,"rotation":rotation,"seed":261226+i} for i,n in enumerate(selected_linears(rank))}
        packed=pack_model(rank,config);cp=save(packed,plan,config,name,outdir);restored=restore(cp)
        with torch.no_grad():torch.testing.assert_close(packed(sample),restored(sample),rtol=0,atol=0)
        opt=use_native_feature_backend(enable_padded_geometry(materialize_on_load(restored)))
        actual=eval_m(opt)
        out[name]={"checkpoint":cp,"packed_payload_bytes":payload_bytes(restored),"packed_payload_reduction_vs_original":1-payload_bytes(restored)/payload_bytes(dense),"serialized_reduction_vs_original":1-cp["total_bytes"]/(ROOT/original).stat().st_size,
          "resident_reduction_vs_original":1-payload_bytes(opt)/payload_bytes(dense),"evaluation":actual,
          "test_delta_vs_rank":actual["test"]["nll"]-baselines["rank_padded_native"]["test"]["nll"],
          "validation_delta_vs_rank":actual["validation"]["nll"]-baselines["rank_padded_native"]["validation"]["nll"],
          "test_delta_vs_frozen":actual["test"]["nll"]-baselines["frozen_dense_native"]["test"]["nll"],
          "test_delta_vs_continued_dense":actual["test"]["nll"]-baselines["continued_dense_native"]["test"]["nll"],
          "speedup_vs_frozen_dense_native":baselines["frozen_dense_native"]["seconds"]/actual["seconds"],
          "speedup_vs_continued_dense_native":baselines["continued_dense_native"]["seconds"]/actual["seconds"]}
    paths=["src/axiom_gtc/geometric_transformer_compression.py","src/axiom_gtc/geometric_attention_padding.py","src/axiom_gtc/geometric_packed_linear.py","src/axiom_gtc/geometric_packed_loading.py","benchmarks/compound_geometric_compression.py"]
    return {"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"rank_checkpoint":chosen,"baselines":baselines,"arms":out,
      "scope":"Actual validation-selected fine-tuned hybrid rank factors, fixed standard 8-bit direct/orthogonal policies (no additional fit or test-based choice), actual packed checkpoint plus config, expand only low-rank factors on load, exact padded attention layout and same native quantum circuit backend on matched dense controls. Reused test corpus exploratory. No generic/fault-tolerant/comparable continued-dense superiority claim."}
if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(Path(a.checkpoint_dir).resolve()),indent=2)+"\n")
