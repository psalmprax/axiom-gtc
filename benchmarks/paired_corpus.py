"""Interleaved independent-window A/B at identical batch size and projected rows."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from standard_corpus import DATASET,REV,FILE,SHA,CorpusWorkspace,evaluate
from axiom_gtc.native_neox import NativeNeoX
from axiom_gtc.download_retry import retry_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--path',type=Path,required=True)
    p.add_argument('--library',required=True)
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--panels',action='store_true')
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
    test = ids[:,65536:69632]
    if test.shape!=(1,4096):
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
            op.enable_blas_prefill(tile_rows=512)
        native = CorpusWorkspace(op,'native-windows',64,32,4)
        timings = {'dense':[], 'native':[]}
        quality = {}
        for r in range(-1,a.rounds):
            order = [('dense',dense),('native',native)]
            for k,fn in order[::(-1 if r%2 else 1)]:
                pred = []
                row = evaluate(None,ids[:,:256] if r<0 else test,window=64,stride=32,
                               batch_size=4,selected_logits=fn,predictions=pred)
                if r<0:
                    continue
                timings[k].append(row['elapsed_seconds'])
                if quality.setdefault(k,(pred,row['nll'])) != (pred,row['nll']):
                    raise RuntimeError('repeat mismatch')
        speed = statistics.median(timings['dense'])/statistics.median(timings['native'])
        delta = quality['native'][1]-quality['dense'][1]
        agreement = sum(x==y for x,y in zip(quality['dense'][0],quality['native'][0],
                                           strict=True))/4095
        print(json.dumps(dict(model=src['model'],revision=src['revision'],policy=src['compression_policy'],
                              split='test',offset=65536,positions=4095,dataset_sha256=SHA,
                              seconds=timings,speedup=speed,nll_delta=delta,agreement=agreement,
                              dense_nll=quality['dense'][1],native_nll=quality['native'][1],
                              passed=speed>=1.25 and delta<=.005 and agreement>=.98,
                              panel_bytes=panel_bytes,workspace_bytes=native.storage.nbytes,output_calls=native.calls,
                              native_capacity=op.buffer_capacity_bytes()),allow_nan=False))
    finally:
        op.close()


if __name__ == '__main__':
    main()
