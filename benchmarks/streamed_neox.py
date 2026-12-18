"""Layer-streamed FP32 vs AXIOM mixed-row accuracy on pinned NeoX weights.

Use the actual HF transformer block. Keep one block resident, converting
its four projections in bounded shards after evaluating the dense path.
This measures quality, not persistent serving memory or inference speed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXLayer, GPTNeoXRotaryEmbedding
from axiom_gtc.mixed_precision import MixedLinear
from pretrained_mixed import TRAIN, ADMISSION, EVAL

LARGE = 'c0e3eee36dc47af0c49f361c74cfe459c09f7f23'
DIGESTS = {
    'model-00001-of-00002.safetensors': '34782c3cf3cd80d1eae11d42f1b23c024226651da9c3f2ad61e35afbd724f62b',
    'model-00002-of-00002.safetensors': 'f73019e3a2ce46f8a57f3a35509900df3bb21051da3d28408c646487e6c4451c',
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError('model digest')


class Projection(nn.Module):
    def __init__(self, layer, calibration, counts):
        super().__init__()
        self.bias = layer.bias
        self.plans = []
        n = layer.in_features
        for w in layer.weight.split(4_000_000//n):
            plan = MixedLinear(w, calibration[0], calibration[1],
                               atol=.0001, rtol=.0001, precision_ladder=(8,16,32))
            self.plans.append(plan)
            for bits, rows in plan.counts.items():
                counts[bits] += rows

    def forward(self, x):
        flat = x.flatten(0,1)
        z = torch.cat([p.apply(flat) for p in self.plans], dim=1)
        return (z if self.bias is None else z+self.bias).view(*x.shape[:2], -1)


@torch.no_grad()
def run(path, large):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    config._attn_implementation = 'eager'
    if config.model_type != 'gpt_neox' or (config.hidden_size, config.num_hidden_layers) != (
            (4096, 32) if large else (512, 6)):
        raise ValueError('unexpected NeoX architecture')
    if large:
        for name, digest in DIGESTS.items():
            verify(path/name, digest)
        index = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        if set(index.values()) != set(DIGESTS):
            raise ValueError('unexpected shards')

    def weight(name):
        shard = index[name] if large else 'model.safetensors'
        with safe_open(path/shard, framework='pt', device='cpu') as f:
            return f.get_tensor(name).to(torch.float32, copy=True)

    def state(model, prefix):
        model.load_state_dict({k:weight(prefix+k) for k in model.state_dict()}, assign=True)
        return model.eval().requires_grad_(False)

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = torch.tensor([tok.encode(t, add_special_tokens=False)[:17]
                        for t in (TRAIN[0], ADMISSION[0], *EVAL)])
    t = time.perf_counter()
    x = F.embedding(ids[:,:16], weight('gpt_neox.embed_in.weight'))
    mixed = x[2:].clone()
    pos = torch.arange(16)[None]
    rope = GPTNeoXRotaryEmbedding(config=config)(x,pos)
    mask = torch.full((1,1,16,16),torch.finfo(x.dtype).min).triu(1)
    args = dict(attention_mask=mask, position_ids=pos, position_embeddings=rope)
    counts = {8:0,16:0,32:0}
    payload = 0
    for i in range(config.num_hidden_layers):
        with torch.device('meta'):
            block = GPTNeoXLayer(config,i)
        state(block, f'gpt_neox.layers.{i}.')
        linears = {k:m for k,m in block.named_modules() if type(m) is nn.Linear}
        if len(linears) != 4:
            raise ValueError('projection coverage')
        inputs = {}
        hooks = [m.register_forward_pre_hook(
            lambda _m,a,k=k: inputs.__setitem__(k,a[0][:2].clone())) for k,m in linears.items()]
        x = block(x,**args)[0]
        for hook in hooks:
            hook.remove()
        for k,m in linears.items():
            op = Projection(m, inputs[k], counts)
            payload += sum(p.storage_bytes for p in op.plans)
            block.set_submodule(k,op)
        mixed = block(mixed,**args)[0]
        del block, linears, inputs, m, op
        print(f'layer {i+1} completed',file=__import__('sys').stderr,flush=True)
    norm = state(nn.LayerNorm(config.hidden_size,eps=config.layer_norm_eps),
                 'gpt_neox.final_layer_norm.')
    head = weight('embed_out.weight')
    ref, got = (F.linear(norm(y),head) for y in (x[2:],mixed))
    if not large:
        oracle = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, use_safetensors=True,
            dtype=torch.float32,attn_implementation='eager').eval()
        torch.testing.assert_close(ref,oracle(ids[2:,:16],use_cache=False).logits,
                                   atol=.0005,rtol=.00005)
    target = ids[2:,1:].flatten()
    a,b = [float(F.cross_entropy(y.flatten(0,1),target)) for y in (ref,got)]
    top = float((ref.argmax(-1)==got.argmax(-1)).double().mean())
    return dict(model='pythia-6.9b' if large else 'pythia-70m',
                verified_weights_revision=LARGE if large else None,
                projections=4*config.num_hidden_layers,rows=counts,body_payload_bytes=payload,
                shared_dense_vocab=True,positions=target.numel(),dense_nll=a,mixed_nll=b,
                delta=b-a,agreement=top,quality_passed=b-a<=.005 and top>=.98,
                elapsed_seconds=time.perf_counter()-t,
                process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--large',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(3)
    print(json.dumps(run(a.path,a.large),allow_nan=False))
