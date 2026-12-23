"""Full-parameter Pythia-70M fine-tuning with adaptive fake quantisation.

Use WikiText train for optimisation, validation for fixed-step evaluation.
All parameters get gradients. FP32 master weights remain resident.
"""
import argparse
import hashlib
import json
import math
import resource
import tempfile
from pathlib import Path
from axiom_gtc.adaptive_checkpoint import quantize_rows, unpack_rows, save_adaptive, restore_adaptive
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from transformers import AutoModelForCausalLM, AutoTokenizer
from pretrained_mixed import MODELS
from standard_corpus import DATASET, REV


class AdaptiveRows(nn.Module):
    """Select INT8 for low relative error rows, INT16 for the rest."""
    def __init__(self):
        super().__init__()
        self.register_buffer('low', torch.empty(0,dtype=torch.bool),persistent=False)

    def forward(self, w):
        with torch.no_grad():
            parts = quantize_rows(w)
            self.low = parts[0]
            q = unpack_rows(*parts)
        return (w-w.detach())+q


def tokens(tok, split):
    from huggingface_hub import hf_hub_download
    from pathlib import Path
    import pyarrow.parquet as pq
    path = Path(hf_hub_download(DATASET,f'wikitext-2-raw-v1/{split}-00000-of-00001.parquet',
                                repo_type='dataset',revision=REV))
    text = '\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())
    return torch.tensor(tok.encode(text,add_special_tokens=False,verbose=False)),hashlib.sha256(path.read_bytes()).hexdigest()


def train(steps,seed=4321):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    name, revision = MODELS['pythia']
    tok = AutoTokenizer.from_pretrained(name,revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name,revision=revision,use_safetensors=True,
                                                dtype=torch.float32)
    train_ids, train_hash = tokens(tok,'train')
    val_ids, val_hash = tokens(tok,'validation')
    if train_hash == val_hash:
        raise ValueError('split collision')
    policies = []
    for layer in list(model.gpt_neox.layers.modules()):
        if type(layer) is nn.Linear:
            policy = AdaptiveRows()
            parametrize.register_parametrization(layer,'weight',policy)
            policies.append(policy)
    optimizer = torch.optim.AdamW(model.parameters(),lr=2e-5,foreach=False)
    starts = torch.randint(len(train_ids)-65,(steps,4))
    val = val_ids[:32*65].reshape(32,65)
    def loss(batch):
        logits = model(input_ids=batch[:,:-1],use_cache=False).logits
        return F.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten())
    def evaluate():
        model.eval()
        with torch.no_grad():
            return sum(float(loss(b)) for b in val.split(4))/8

    curve = {0:evaluate()}
    initial = [p.low.clone() for p in policies]
    for i, idx in enumerate(starts,1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        l = loss(train_ids[idx[:,None]+torch.arange(65)])
        l.backward()
        if any(p.grad is None for p in model.parameters()):
            raise RuntimeError('missing gradients')
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if i in (steps//2,steps):
            curve[i] = evaluate()
    if not all(map(math.isfinite,curve.values())):
        raise ValueError('nonfinite validation')
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        path = Path(tmp)/'model.safetensors'
        save_adaptive(model,path)
        size = path.stat().st_size
        restored = restore_adaptive(AutoModelForCausalLM.from_config(model.config),path).eval()
        max_error = 0.
        for batch in val.split(4):
            x = batch[:,:-1]
            before = model(input_ids=x,use_cache=False).logits
            after = restored(input_ids=x,use_cache=False).logits
            torch.testing.assert_close(before,after,atol=0,rtol=0)
            max_error = max(max_error,float((before-after).abs().max()))
    return dict(model=name,revision=revision,seed=seed,steps=steps,train_tokens=steps*256,
                checkpoint_bytes=size,roundtrip_logit_max_error=max_error,
                validation_tokens=2048,train_sha256=train_hash,validation_sha256=val_hash,
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                adaptive_linears=len(policies),changed_precision_rows=sum(
                    int((a!=p.low).sum()) for a,p in zip(initial,policies)),
                validation_nll=curve,improved=curve[steps]<curve[0],
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=64)
    parser.add_argument('--seeds',type=int,nargs='+',default=[4321])
    args = parser.parse_args()
    if not 1 <= len(args.seeds) <= 8 or len(set(args.seeds)) != len(args.seeds):
        parser.error('use one to eight distinct seeds')
    if not 4 <= args.steps <= 1024:
        parser.error('steps must be in [4,1024]')
    for seed in args.seeds:
        print(json.dumps(train(args.steps,seed),allow_nan=False),flush=True)
