"""Actual packed native inference and a predeclared conservative 8-bit tier."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
import torch
import hybrid_quantum_transformer as base
import geometric_packed_transformer as comp
from axiom_gtc.geometric_packed_linear import selected_linears,pack_model,payload_bytes
from axiom_gtc.native_geometric_packed import use_native_packed,NATIVE_LIBRARY

ROOT=Path(__file__).resolve().parents[1]
def run(outdir):
    parts,_=base.data();_,val,test=parts
    receipt=json.loads((ROOT/'benchmarks/geometric-packed-transformer-receipt.json').read_text())
    out={};x,_,_=base.blocks(test);sample=torch.from_numpy(x[:base.BATCH])
    for name in comp.MODELS:
        m=comp.load(name);baseline=base.evaluate(m,test);vbase=base.evaluate(m,val)
        dense_time,dense_trials=comp.inference_time(m,test);arms={}
        configs={arm:(v["selected_config"],v["packed_checkpoint"]) for arm,v in receipt["models"][name]["arms"].items()}
        # Separate exploratory standard tier, not selected by previous test outcomes;
        # report both fixed 8-bit basis policies and both quality outcomes.
        for rotation in (False,True):
            arm="fixed8_orthogonal" if rotation else "fixed8_direct"
            config={n:{"bits":8,"group_size":32,"rotation":rotation,"seed":261226+i} for i,n in enumerate(selected_linears(m))}
            p=pack_model(m,config);cp=comp.save_packed(name,arm,p,config,outdir);configs[arm]=(config,cp)
        for arm,(config,cp) in configs.items():
            p=comp.restore(cp);n=use_native_packed(p)
            with torch.no_grad():a=p(sample);b=n(sample);err=float((a-b).abs().max());torch.testing.assert_close(a,b,rtol=0,atol=2e-5)
            v=base.evaluate(n,val);t=base.evaluate(n,test)
            native_time,nt=comp.inference_time(n,test);packed_time,pt=comp.inference_time(p,test)
            payload=payload_bytes(n)
            arms[arm]={"config":config,"checkpoint":cp,"validation":v,"test":t,"validation_nll_delta":v['nll']-vbase['nll'],"test_nll_delta":t['nll']-baseline['nll'],
                "quality_gate_pass":v['nll']-vbase['nll']<=comp.GATE and t['nll']-baseline['nll']<=comp.GATE,
                "payload_bytes":payload,"payload_reduction":1-payload/payload_bytes(m),"serialized_reduction":1-cp['total_bytes']/(ROOT/comp.MODELS[name][0]).stat().st_size,
                "packed_native_max_logit_error":err,"native_seconds":native_time,"native_trials":nt,"torch_packed_seconds":packed_time,"torch_packed_trials":pt,
                "native_vs_torch_packed_speedup":packed_time/native_time,"native_vs_dense_speedup":dense_time/native_time}
            print(name,arm,arms[arm]["test_nll_delta"],arms[arm]["native_vs_dense_speedup"],flush=True)
        out[name]={"baseline_test":baseline,"baseline_validation":vbase,"dense_seconds":dense_time,"dense_trials":dense_trials,"arms":arms}
    paths=["src/axiom_gtc/geometric_packed_linear.py","src/axiom_gtc/native_geometric_packed.py","native/geometric_packed/geometric_packed.c","native/geometric_packed/build.sh","benchmarks/geometric_packed_transformer.py","benchmarks/native_geometric_packed_transformer.py"]
    return {"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in paths},"native_binary_sha256":hashlib.sha256(NATIVE_LIBRARY.read_bytes()).hexdigest(),"models":out,
      "scope":"Actual selected packed checkpoints plus fixed 8-bit standard tier, native classical CPU float accumulation with on-demand signed 8-bit temporary codes, no persistent FP32 weight matrix, same held-out model/targets. Fixed8 tier is a follow-up exploratory comparison on reused test data; no independent unseen quality claim. Full test-block latency incl unpack/transform/output; not quantized integer hardware or speed superiority unless measured."}
if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(Path(a.checkpoint_dir).resolve()),indent=2)+"\n")
