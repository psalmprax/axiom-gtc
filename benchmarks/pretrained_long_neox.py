"""Full causal attention stress test beyond Pythia's training length.

Keep pretrained weights and RoPE frequencies unchanged. Extend only the
position limit. Report extrapolation separately from in-domain performance.
"""
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from huggingface_hub import snapshot_download
from axiom_gtc.native_neox import NativeNeoX
from pretrained_mixed import MODELS
from resident_neox import text_ids


@torch.no_grad()
def main():
    name, revision = MODELS['pythia']
    path = snapshot_download(name,revision=revision,allow_patterns=['*.json','*.safetensors'])
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,use_safetensors=True,
                                                attn_implementation='sdpa',dtype=torch.float32)
    model.eval().requires_grad_(False)
    cfg = model.config
    original = cfg.max_position_embeddings
    cfg.max_position_embeddings = 32768
    ids = text_ids(path,131072,32768)
    anchors = [2048,8192,8193,16384,16385,32767,32768]
    # PyTorch's memory-efficient SDPA is causal with no past and no mask.
    # Materialise the vocabulary only at the tested positions.
    t = time.perf_counter()
    positions = torch.arange(len(ids))[None]
    base = model.gpt_neox
    x = base.embed_in(ids)[None]
    rope = base.rotary_emb(x,positions)
    for block in base.layers:
        x = block(x,position_ids=positions,position_embeddings=rope)[0]
    ref = model.embed_out(base.final_layer_norm(x[0,torch.tensor(anchors)-1]))
    del x
    oracle_s = time.perf_counter()-t
    check = model(ids[None,:2048],use_cache=False,logits_to_keep=1).logits[0,-1]
    torch.testing.assert_close(ref[0],check,atol=.01,rtol=.001)
    op = NativeNeoX(model,os.environ['GTC_NATIVE_LIBRARY'],capacity=32768,threads=2,kv_budget=1<<30)
    try:
        op.enable_blas_prefill()
        op.enable_final_layer_pruning()
        initial = op.buffer_capacity_bytes()
        out = np.empty((1,cfg.vocab_size),np.float32)
        for end,y in zip(anchors,ref,strict=True):
            start = time.perf_counter()
            op.run(ids[op.position:end].numpy(),last_only=True,out=out)
            z = torch.from_numpy(out[0])
            if not torch.isfinite(z).all() or op.position != end or op.buffer_capacity_bytes()!=initial:
                raise RuntimeError('invalid native long-context state')
            print(json.dumps(dict(model=name,revision=revision,context=end,trained_context=original,
                                  extrapolated=end>original,torch_reference_seconds=oracle_s,
                                  native_segment_seconds=time.perf_counter()-start,
                                  peak_vector_capacity=initial,agreement=bool(z.argmax()==y.argmax()),
                                  max_abs_error=float((z-y).abs().max()),
                                  rms_error=float((z-y).square().mean().sqrt()))),flush=True)
    finally:
        op.close()


if __name__ == '__main__':
    main()
