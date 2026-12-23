"""Check 8K–32K native causal attention against a bounded PyTorch oracle.

Random one-layer NeoX with a declared 32768 context. The oracle computes
only the requested queries against every prior key. No quadratic mask.
"""
import json
import math
import os
import time
import numpy as np
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb
from axiom_gtc.native_neox import NativeNeoX


@torch.no_grad()
def oracle(model, ids):
    base = model.gpt_neox
    block = base.layers[0]
    x = base.embed_in(ids)
    positions = torch.arange(len(ids))[None]
    cos,sin = base.rotary_emb(x[None],positions)
    q,k,v = block.attention.query_key_value(block.input_layernorm(x)).reshape(
        1,len(ids),2,3,16).transpose(1,2).unbind(3)
    q,k = apply_rotary_pos_emb(q,k,cos,sin)
    p = (q[:,:,-1:] @ k.transpose(-2,-1) / math.sqrt(16)).softmax(-1)
    a = block.attention.dense((p@v).reshape(1,32))
    y = x[-1:] + (a + block.mlp(block.post_attention_layernorm(x[-1:])))
    return model.embed_out(base.final_layer_norm(y))


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(130)
    cfg = GPTNeoXConfig(hidden_size=32,num_attention_heads=2,num_hidden_layers=1,
                        intermediate_size=64,vocab_size=97,max_position_embeddings=32768,
                        use_parallel_residual=True,rotary_pct=.5)
    model = GPTNeoXForCausalLM(cfg).eval().requires_grad_(False)
    ids = torch.randint(0,97,(32768,))
    torch.testing.assert_close(oracle(model,ids[:97]),
                               model(ids[None,:97]).logits[:,-1],atol=1e-5,rtol=1e-5)
    op = NativeNeoX(model,os.environ['GTC_NATIVE_LIBRARY'],capacity=len(ids),threads=2)
    out = np.empty((1,97),np.float32)
    try:
        op.enable_final_layer_pruning()
        initial = op.buffer_capacity_bytes()
        for end in (8192,8193,16384,16385,32767,32768):
            t = time.perf_counter()
            op.run(ids[op.position:end].numpy(),last_only=True,out=out)
            elapsed = time.perf_counter()-t
            ref = oracle(model,ids[:end])
            torch.testing.assert_close(torch.from_numpy(out),ref,atol=2e-5,rtol=2e-5)
            if op.position != end or op.buffer_capacity_bytes() != initial:
                raise ValueError('capacity change')
            print(json.dumps(dict(context=end,segment_seconds=elapsed,capacity=initial,
                                  max_abs_error=float((torch.from_numpy(out)-ref).abs().max()))))
        try:
            op.run(ids[:1].numpy())
        except ValueError:
            return
        raise AssertionError('capacity overflow accepted')
    finally:
        op.close()


if __name__ == '__main__':
    main()
