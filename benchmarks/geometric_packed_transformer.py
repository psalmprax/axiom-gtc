"""Validation-selected packed geometric quantization of actual trained models."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
import torch
import hybrid_quantum_transformer as base
from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
from axiom_gtc.sparse_causal_quantum_ffn import sparse_quantum_transformer
from axiom_gtc.geometric_packed_linear import GeometricPackedLinear,selected_linears,pack_model,payload_bytes

ROOT=Path(__file__).resolve().parents[1]
GATE=.005
MODELS={
    "classical_wall":("benchmarks/data/qtransformer-checkpoints/classical-wall-seed261226.npz",lambda:HybridQuantumTransformer("classical")),
    "sparse_hybrid":("benchmarks/data/qtransformer-sparse/hybrid-matched-seed261226.npz",lambda:sparse_quantum_transformer("hybrid")),
}

def load(name):
    path,factory=MODELS[name];m=factory()
    with np.load(ROOT/path) as data:m.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return m.eval()

def pack_options(m,val,baseline,rotations):
    """Validation-only greedy selection; all candidate trials retained."""
    layers=selected_linears(m);items=[];trials=[]
    for i,(name,layer) in enumerate(layers.items()):
        dense=layer.weight.numel()*layer.weight.element_size()
        for bits in (8,4,2):
            for group in (16,32):
                for rotation in rotations:
                    options={"bits":bits,"group_size":group,"rotation":rotation,"seed":261226+i}
                    module=GeometricPackedLinear(layer,**options)
                    saved=dense-module.stored_weight_bytes
                    if saved<=0:continue
                    config={name:options}
                    s=base.evaluate(pack_model(m,config,materialized=True),val)
                    delta=s["nll"]-baseline
                    item=(max(delta,0)/saved,-saved,delta,name,options,module.stored_weight_bytes)
                    items.append(item)
                    trials.append({"layer":name,"options":options,"saved_weight_bytes":saved,"validation_delta":delta})
    items.sort(key=lambda i:(i[0],i[1],i[2],i[3],i[4]["bits"],i[4]["group_size"],i[4]["rotation"]))
    config={};cost={name:m.weight.numel()*m.weight.element_size() for name,m in layers.items()};decisions=[]
    val_metric=base.evaluate(m,val)
    for _,_,delta,name,options,option_cost in items:
        if option_cost>=cost[name]:continue
        proposed={**config,name:options}
        s=base.evaluate(pack_model(m,proposed,materialized=True),val);diff=s["nll"]-baseline
        admitted=diff<=GATE
        decisions.append({"layer":name,"options":options,"combined_validation_delta":diff,"admitted":admitted})
        if admitted:config=proposed;cost[name]=option_cost;val_metric=s
    return config,{"single_layer_trials":trials,"combined_trials":decisions,"selected_materialized_validation":val_metric}

def save_packed(name,arm,m,config,outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    file=outdir/f"{name}-{arm}.npz";meta=outdir/f"{name}-{arm}.json"
    np.savez_compressed(file,**{k:v.detach().cpu().numpy() for k,v in m.state_dict().items()})
    meta.write_text(json.dumps({"architecture":name,"config":config},sort_keys=True,separators=(",",":"))+"\n")
    return {"path":str(file.relative_to(ROOT)),"sha256":hashlib.sha256(file.read_bytes()).hexdigest(),"bytes":file.stat().st_size,"metadata_path":str(meta.relative_to(ROOT)),"metadata_sha256":hashlib.sha256(meta.read_bytes()).hexdigest(),"metadata_bytes":meta.stat().st_size,"total_bytes":file.stat().st_size+meta.stat().st_size}

def restore(cp):
    meta=json.loads((ROOT/cp["metadata_path"]).read_text());m=pack_model(MODELS[meta["architecture"]][1](),meta["config"])
    with np.load(ROOT/cp["path"]) as data:m.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return m.eval()

@torch.no_grad()
def inference_time(m,part):
    x,_,_=base.blocks(part);x=torch.from_numpy(x);t=[]
    for _ in range(3):
        start=time.perf_counter()
        for i in range(0,len(x),base.BATCH):m(x[i:i+base.BATCH])
        t.append(time.perf_counter()-start)
    return statistics.median(t),t

def run(outdir):
    parts,meta=base.data();_,val,test=parts;out={}
    x,_,_=base.blocks(test);sample=torch.from_numpy(x[:base.BATCH])
    for name in MODELS:
        m=load(name);v=base.evaluate(m,val);t=None;raw=payload_bytes(m);origin=ROOT/MODELS[name][0]
        record={"baseline":{"validation":v,"payload_bytes":raw,"checkpoint_bytes":origin.stat().st_size,"checkpoint_sha256":hashlib.sha256(origin.read_bytes()).hexdigest()},"arms":{}}
        # Only validation is read during rank/bit selection.
        configs={}
        for arm,rotations in (("direct",(False,)),("orthogonal",(True,)),("mixed",(False,True))):
            start=time.perf_counter();config,details=pack_options(m,val,v["nll"],rotations);seconds=time.perf_counter()-start
            configs[arm]=(config,details,seconds)
            print(name,arm,"selected",len(config),"seconds",round(seconds,2),flush=True)
        t=base.evaluate(m,test);elapsed,itrials=inference_time(m,test);record["baseline"].update(test=t,inference_seconds=elapsed,inference_trials=itrials)
        for arm,(config,details,seconds) in configs.items():
            p=pack_model(m,config);materialized=pack_model(m,config,materialized=True)
            cp=save_packed(name,arm,p,config,outdir);reloaded=restore(cp)
            with torch.no_grad():
                logits=p(sample);ref=materialized(sample);again=reloaded(sample)
                difference=float((logits-ref).abs().max());torch.testing.assert_close(logits,again,rtol=0,atol=0)
            tv=base.evaluate(reloaded,val);tt=base.evaluate(reloaded,test);timep,trials=inference_time(reloaded,test)
            record["arms"][arm]={"selected_config":config,"selection":details,"selection_seconds":seconds,"validation":tv,"test":tt,
              "validation_nll_delta":tv["nll"]-v["nll"],"test_nll_delta":tt["nll"]-t["nll"],"quality_gate_pass":tv["nll"]-v["nll"]<=GATE and tt["nll"]-t["nll"]<=GATE,
              "actual_payload_bytes":payload_bytes(reloaded),"payload_reduction":1-payload_bytes(reloaded)/raw,"serialized_reduction":1-cp["total_bytes"]/origin.stat().st_size,
              "packed_checkpoint":cp,"max_materialized_logit_difference":difference,"inference_seconds":timep,"inference_trials":trials,"inference_speedup":elapsed/timep}
        out[name]=record
    paths=["src/axiom_gtc/geometric_packed_linear.py","src/axiom_gtc/hybrid_quantum_transformer.py","src/axiom_gtc/sparse_causal_quantum_ffn.py","benchmarks/geometric_packed_transformer.py","benchmarks/hybrid_quantum_transformer.py"]
    return {"data":meta,"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"quality_gate_max_nll_delta":GATE,"models":out,
      "selection_scope":"2/4/8-bit symmetric groupwise16/32, fixed per-layer seed, direct/orthogonal-only/mixed candidates. Full validation-only single layer sensitivity ranking then greedy combined validation admission. Held-out test evaluated after final configurations fixed. Actual packed tensor and metadata checkpoint bytes, no cached dequantization. Inference timings include unpacking and basis transforms. Not a fused quantized kernel or generic LLM claim."}

if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(Path(a.checkpoint_dir).resolve()),indent=2)+"\n")
