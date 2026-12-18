"""Measure resident inference separately from the layer-streamed dense oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXLayer, GPTNeoXRotaryEmbedding

from axiom_gtc.native_neox import NativeNeoX, blas_tile_rows
from standard_corpus import DATASET, REV, FILE, SHA
from streamed_neox import LARGE, DIGESTS, verify
from pretrained_mixed import MODELS


def text_ids(path, offset, count):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    file = Path(hf_hub_download(DATASET,FILE,repo_type='dataset',revision=REV))
    verify(file,SHA)
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    text = '\n\n'.join(pq.read_table(file,columns=['text']).column('text').to_pylist())
    ids = tok.encode(text,add_special_tokens=False,verbose=False)[offset:offset+count]
    if len(ids) != count:
        raise ValueError('incomplete evaluation')
    return torch.tensor(ids)


@torch.no_grad()
def dense_reference(path, config, ids, large):
    """No complete FP32 model is allocated at any point."""
    if large:
        for name,digest in DIGESTS.items():
            verify(path/name,digest)
        files = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        if set(files.values()) != set(DIGESTS):
            raise ValueError('checkpoint shard identity')

    def weight(name):
        shard = files[name] if large else 'model.safetensors'
        with safe_open(path/shard,framework='pt',device='cpu') as src:
            return src.get_tensor(name).to(torch.float32,copy=True)

    def state(mod,prefix):
        mod.load_state_dict({k:weight(prefix+k) for k in mod.state_dict()},assign=True)
        return mod.eval().requires_grad_(False)

    n = ids.shape[1]
    x = F.embedding(ids,weight('gpt_neox.embed_in.weight'))
    pos = torch.arange(n)[None]
    rope = GPTNeoXRotaryEmbedding(config=config)(x,pos)
    mask = torch.full((1,1,n,n),torch.finfo(x.dtype).min).triu(1)
    for i in range(config.num_hidden_layers):
        with torch.device('meta'):
            block = GPTNeoXLayer(config,i)
        state(block, f'gpt_neox.layers.{i}.')
        x = block(x,attention_mask=mask,position_ids=pos,position_embeddings=rope)[0]
        del block
    norm = state(torch.nn.LayerNorm(config.hidden_size,eps=config.layer_norm_eps),
                 'gpt_neox.final_layer_norm.')
    return F.linear(norm(x),weight('embed_out.weight'))


def rss_kib():
    with open('/proc/self/status') as f:
        return int(next(l for l in f if l.startswith('VmRSS:')).split()[1])


@torch.no_grad()
def run(path,large,phase,reference,grouped=False,extended=False):
    cfg = AutoConfig.from_pretrained(path,local_files_only=True)
    cfg._attn_implementation = 'eager'
    if (cfg.hidden_size,cfg.num_hidden_layers) != ((4096,32) if large else (512,6)):
        raise ValueError('unexpected model')
    revision = LARGE if large else MODELS['pythia'][1]
    offset,batch,context = (172032,4,64) if extended else (81920,3,32)
    ids = text_ids(path,offset,batch*(context+1)).reshape(batch,context+1)
    identity = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    if phase == 'reference':
        from safetensors.torch import save_file
        ref = dense_reference(path,cfg,ids[:,:context],large)
        save_file({'logits':ref},str(reference),metadata=dict(revision=revision,tokens=identity))
        return dict(phase=phase,revision=revision,token_digest=identity,
                    reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())

    with safe_open(reference,framework='pt',device='cpu') as src:
        if src.metadata() != dict(revision=revision,tokens=identity):
            raise ValueError('reference identity')
        ref = src.get_tensor('logits')
        if ref.dtype!=torch.float32 or ref.shape!=(batch,context,cfg.vocab_size) or not torch.isfinite(ref).all():
            raise ValueError('invalid dense oracle')
    if large:
        for name,digest in DIGESTS.items():
            verify(path/name,digest)
    # Extended holdout uses one reusable output and a single KV window.
    # Avoid constructing a full validation batch inside a serving process.
    microbatch = 1 if extended else batch
    base = rss_kib()
    started = time.perf_counter()
    op = NativeNeoX.from_safetensors(cfg,path,os.environ['GTC_NATIVE_LIBRARY'],
                                    capacity=context*microbatch,threads=2,bits=8,vocab_bits=16,
                                    group_size=64 if grouped else None,kv_budget=1<<29)
    try:
        tile = blas_tile_rows(op.projection_width)
        if op.blas_available:
            op.enable_blas_prefill(tile_rows=tile)
        else:
            tile = 0
        load = time.perf_counter()-started
        before = op.buffer_capacity_bytes()
        z = np.empty((microbatch,context,cfg.vocab_size),np.float32)
        elapsed = 0.
        correct = 0
        total = batch*context
        dense = actual = 0.
        for start_at in range(0,batch,microbatch):
            subset = slice(start_at,start_at+microbatch)
            t = time.perf_counter()
            op.windows(ids[subset,:context].contiguous().numpy(),0,context,out=z)
            elapsed += time.perf_counter()-t
            if start_at == 0:
                cache_reference = z[0,-8:].copy()
            predictions = torch.from_numpy(z)
            targets = ids[subset,1:].flatten()
            a,b = [float(F.cross_entropy(y.flatten(0,1),targets)) for y in (ref[subset],predictions)]
            dense += a*microbatch/batch
            actual += b*microbatch/batch
            correct += int((predictions.argmax(-1)==ref[subset].argmax(-1)).sum())
        agree = correct/total
        # Exercise persistent cached decoding against the independent-window path.
        op.reset()
        op.run(ids[0,:context-8].numpy(),last_only=True)
        samples = []
        diff = 0.
        for j in range(context-8,context):
            start = time.perf_counter()
            y = op.run(ids[0,j:j+1].numpy(),last_only=True)
            samples.append(time.perf_counter()-start)
            diff = max(diff,float(np.max(np.abs(y-cache_reference[j-context]))))
        if before != op.buffer_capacity_bytes():
            raise ValueError('backing allocation changed')
        return dict(phase=phase,revision=revision,token_digest=identity,
                    reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                    positions=total,batch=microbatch,windows=batch,context=context,body_bits=8,vocab_bits=16,
                    offset=offset,group_size=64 if grouped else None,
                    dense_nll=dense,native_nll=actual,delta=actual-dense,agreement=agree,
                    quality_passed=actual-dense<=.005 and agree>=.98,
                    load_seconds=load,prefill_seconds=elapsed,blas_tile=tile,
                    median_cached_seconds=statistics.median(samples),decode_samples=len(samples),
                    cached_vs_batch_max_error=diff,capacity_bytes=before,
                    rss_before_kib=base,rss_loaded_kib=rss_kib(),
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    finally:
        op.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--large',action='store_true')
    parser.add_argument('--extended',action='store_true')
    parser.add_argument('--grouped',action='store_true')
    parser.add_argument('--phase',choices=('reference','resident'),required=True)
    parser.add_argument('--reference',type=Path,required=True)
    a = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(a.path,a.large,a.phase,a.reference,a.grouped,a.extended),allow_nan=False))
