"""Interleaved independent-window A/B at identical batch size and projected rows."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import tracemalloc
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from standard_corpus import DATASET,REV,FILE,SHA,CorpusWorkspace,evaluate,reference_score
from axiom_gtc.native_neox import NativeNeoX, blas_tile_rows
from axiom_gtc.download_retry import retry_download


def allocation_probe(op, workspace, ids):
    """Measure incremental traced high water with and without caller storage.

    The reusable output is already part of the serving working set. Its
    capacity is reported separately. Neither sample estimates process RSS.
    """
    x = ids[0,:256].reshape(4,64)
    tokens = x[:,:63].contiguous().numpy()
    if tracemalloc.is_tracing():
        raise RuntimeError('allocation probe requires a fresh tracer')
    initial = op.buffer_capacity_bytes()
    op.reset()
    probe = op.windows(tokens,31,32)
    ref = hashlib.sha256(probe).hexdigest()
    del probe
    peaks = {}
    out = workspace.storage.reshape(4,32,op.v)
    for name,buf in [('fresh',None),('reused',out)]:
        tracemalloc.start()
        try:
            for _ in range(3):
                z = op.windows(tokens,31,32,out=buf)
                if (buf is not None and z is not buf) or hashlib.sha256(z).hexdigest()!=ref:
                    raise RuntimeError('buffer replay mismatch')
                del z
            peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    if initial!=op.buffer_capacity_bytes():
        raise RuntimeError('native working set changed')
    return dict(incremental_traced_peak_bytes=peaks,backing_bytes=out.nbytes,
                native_capacity_unchanged=True,output_sha256=ref,
                reduction_bytes=peaks['fresh']-peaks['reused'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--path',type=Path,required=True)
    p.add_argument('--library',required=True)
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--panels',action='store_true')
    p.add_argument('--scoring',choices=('torch','native','both'),default='torch',
                   help='use fused scoring for native only or for both routes')
    p.add_argument('--offset',type=int,default=65536)
    p.add_argument('--tokens',type=int,default=4096)
    a = p.parse_args()
    if not 2 <= a.rounds <= 12 or a.rounds%2:
        p.error('use an even number of rounds from 2 to 12')
    torch.set_num_threads(2)
    src = json.loads((a.path/'source.json').read_text())
    if src['model'] != 'EleutherAI/pythia-70m':
        raise ValueError('co-resident budget for 70M only')
    path = Path(retry_download(hf_hub_download,DATASET,FILE,repo_type='dataset',revision=REV))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('corpus digest')
    tok = AutoTokenizer.from_pretrained(src['path'], local_files_only=True)
    text = '\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())
    ids = tok(text,return_tensors='pt',add_special_tokens=False,verbose=False).input_ids
    if a.offset < 65536 or not 1024 <= a.tokens <= 200000:
        raise ValueError('holdout budget')
    test = ids[:,a.offset:a.offset+a.tokens]
    if test.shape!=(1,a.tokens):
        raise ValueError('holdout coverage')
    model = AutoModelForCausalLM.from_pretrained(src['path'],local_files_only=True,
                                                 use_safetensors=True,dtype=torch.float32).eval()
    def dense(x,first,count):
        return model(input_ids=x[:,:first+count].contiguous(),use_cache=False,
                     logits_to_keep=torch.arange(first,first+count)).logits
    op = NativeNeoX.from_bundle(model.config,a.path/'bundle',a.library,capacity=256,threads=2)
    try:
        op.enable_final_layer_pruning()
        panel_bytes = op.prepare_panels() if a.panels else 0
        if a.panels and not panel_bytes:
            raise RuntimeError("AVX-512 panel kernel unavailable")
        if not a.panels:
            op.enable_blas_prefill(tile_rows=blas_tile_rows(op.projection_width))
        native = CorpusWorkspace(op,'native-windows',64,32,4)
        from axiom_gtc.corpus_score import CorpusScorer
        fused = CorpusScorer(a.library,128,threads=2)
        allocation = allocation_probe(op,native,ids)
        timings = {'dense':[], 'native':[]}
        quality = {}
        for r in range(-1,a.rounds):
            order = [('dense',dense),('native',native)]
            for k,fn in order[::(-1 if r%2 else 1)]:
                pred = []
                row = evaluate(None,ids[:,:256] if r<0 else test,window=64,stride=32,
                               batch_size=4,selected_logits=fn,predictions=pred,
                               scorer=fused if a.scoring in ('both', k) else None)
                if r<0:
                    continue
                timings[k].append(row['elapsed_seconds'])
                if quality.setdefault(k,(pred,row['nll'])) != (pred,row['nll']):
                    raise RuntimeError('repeat mismatch')
        # Always verify both routes outside the timings using binary64
        # cross entropy. Torch FP32 can discard the long vocabulary tail.
        verified = {}
        for k,fn in [('native',native),('dense',dense)]:
            pred = []
            row = evaluate(None,test,window=64,stride=32,batch_size=4,
                           selected_logits=fn,predictions=pred,scorer=reference_score)
            if pred != quality[k][0]:
                raise RuntimeError('prediction replay mismatch')
            if a.scoring in ('both',k) and abs(row['nll']-quality[k][1]) > 2e-6:
                raise RuntimeError(f'fused scorer disagrees with FP64 replay on {k}')
            verified[k] = row['nll']
        speed = statistics.median(timings['dense'])/statistics.median(timings['native'])
        delta = verified['native']-verified['dense']
        agreement = sum(x==y for x,y in zip(quality['dense'][0],quality['native'][0],
                                           strict=True))/(a.tokens-1)
        print(json.dumps(dict(model=src['model'],revision=src['revision'],policy=src['compression_policy'],
                              split='test',offset=a.offset,positions=a.tokens-1,scoring=a.scoring,torch_replay_nll=verified,dataset_sha256=SHA,
                              seconds=timings,speedup=speed,nll_delta=delta,agreement=agreement,
                              dense_nll=quality['dense'][1],native_nll=quality['native'][1],
                              passed=speed>=1.25 and delta<=.005 and agreement>=.98,
                              allocation_probe=allocation,panel_bytes=panel_bytes,workspace_bytes=native.storage.nbytes,output_calls=native.calls,
                              native_capacity=op.buffer_capacity_bytes()),allow_nan=False))
    finally:
        op.close()


if __name__ == '__main__':
    main()
