"""Reproducible WikiText-2 raw test perplexity with bounded windows.

Pinned dataset revision and content digest; evaluate first N tokens or full
test split. Each target token is scored once using preceding context.
"""
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import torch
from pretrained_mixed import MODELS
DATASET='Salesforce/wikitext'
REV='00aa25585682d4957f9e86edc73f59be7419af99'
FILE='wikitext-2-raw-v1/test-00000-of-00001.parquet'
SHA='3ee89cd6a2ab912afd5d01e98867b46a67d9ec7a9eca0910e5e4c3cdd4cc1925'
def evaluate(model,ids,*,window=128,stride=64,selected_logits=None):
    if ids.ndim!=2 or ids.shape[0]!=1 or ids.shape[1]<2 or not 1<=stride<window<=1024:raise ValueError('evaluation window')
    n=ids.shape[1];total=0;loss=0.;start=time.perf_counter_ns()
    with torch.inference_mode():
        prev=1
        for end in range(min(window,n),n+stride,stride):
            end=min(end,n);begin=max(0,end-window);x=ids[:,begin:end]
            first=max(prev,begin+1);k=end-first
            if k>0:
                z=(model(input_ids=x,use_cache=False).logits[:,first-begin-1:end-begin-1] if selected_logits is None else selected_logits(x,first-begin-1,k))
                if z.ndim!=3 or z.shape[:2]!=(1,k):raise ValueError('selected logits shape')
                target=ids[:,first:end]
                if not torch.isfinite(z).all().item():raise RuntimeError('nonfinite corpus logits')
                loss+=float(torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),target.reshape(-1),reduction='sum'));total+=k
            prev=end
            if end==n:break
    if total!=n-1:raise RuntimeError('incomplete target coverage')
    return dict(nll=loss/total,perplexity=math.exp(min(loss/total,700)),evaluated_tokens=total,elapsed_seconds=(time.perf_counter_ns()-start)/1e9,window=window,stride=stride)
def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from axiom_gtc.download_retry import retry_download
    import pyarrow.parquet as pq
    from axiom_gtc.model_bundle import load_bundle
    from axiom_gtc.sharded_bundle import restore_sharded
    p=argparse.ArgumentParser();p.add_argument('--path',required=True);p.add_argument('--library',required=True);p.add_argument('--arm',choices=('dense','packed','int8','native','native-residual','native-residual-prefill','native-blas'),required=True);p.add_argument('--sharded',action='store_true');p.add_argument('--max-tokens',type=int,default=512);p.add_argument('--window',type=int,default=64);p.add_argument('--stride',type=int,default=32);p.add_argument('--threads',type=int,default=1);a=p.parse_args()
    if a.arm.startswith('native') and not a.sharded:raise ValueError('native corpus requires sharded bundle')
    if not 0<=a.max_tokens<=1000000 or a.max_tokens==1 or not 1<=a.threads<=8:raise ValueError('corpus budget')
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision('highest')
    root=Path(a.path);source=json.loads((root/'source.json').read_text())
    path=retry_download(hf_hub_download,DATASET,FILE,repo_type='dataset',revision=REV);digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest!=SHA:raise RuntimeError('dataset digest mismatch')
    text='\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())
    tok=AutoTokenizer.from_pretrained(source['path'],local_files_only=True,trust_remote_code=False)
    ids=tok(text,return_tensors='pt',add_special_tokens=False,verbose=False).input_ids
    corpus_tokens=ids.shape[1]
    if a.max_tokens:ids=ids[:,:a.max_tokens]
    native=None;selected_logits=None
    if a.arm=='dense':
        model=AutoModelForCausalLM.from_pretrained(source['path'],local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    else:
        config=AutoConfig.from_pretrained(root/'config',local_files_only=True,trust_remote_code=False)
        def factory():
            with init_empty_weights(include_buffers=False):
                return AutoModelForCausalLM.from_config(config,trust_remote_code=False,torch_dtype=torch.float32)
        kernel='int8' if a.arm=='int8' else 'prefill'
        if a.arm.startswith('native'):
            from axiom_gtc.native_neox import NativeNeoX
            from types import SimpleNamespace
            native=NativeNeoX.from_bundle(config,root/'bundle',a.library,capacity=a.window,threads=a.threads)
            if a.arm=='native-blas':native.enable_blas_prefill();native.enable_residual(.02)
            if a.arm=='native-residual':native.enable_residual(.02)
            if a.arm=='native-residual-prefill':native.enable_residual(.02,prefill=True)
            def model(input_ids,use_cache=False):
                if use_cache:raise ValueError('corpus windows are independent')
                native.reset()
                z=native.run(input_ids[0].contiguous().numpy())
                return SimpleNamespace(logits=torch.from_numpy(z)[None])
            def selected_logits(input_ids,first,count):
                native.reset()
                tokens=input_ids[0].contiguous().numpy()
                if a.arm in ('native-residual','native-blas'):
                    # Match the cache-based decoding policy, including all
                    # preceding context and exactly the same scored positions.
                    z=[torch.from_numpy(native.run(tokens[:first+1],last_only=True))]
                    for j in range(first+1,first+count):
                        z.append(torch.from_numpy(native.run(tokens[j:j+1],last_only=True)))
                    return torch.cat(z,dim=0)[None]
                return torch.from_numpy(native.run_range(tokens,first,count))[None]
        elif a.sharded:
            model=restore_sharded(factory,root/'bundle',a.library,kernel=kernel)
            if 'vocab' not in json.loads((root/'bundle'/'manifest.json').read_text()):model.tie_weights()
        else:
            model=load_bundle(factory,root/'bundle',a.library,kernel=kernel);model.tie_weights()
    try:metrics=evaluate(model,ids,window=a.window,stride=a.stride,selected_logits=selected_logits)
    finally:
        stats=None if native is None else native.residual_stats()
        if native is not None:native.close()
    print(json.dumps(dict(dataset=DATASET,dataset_revision=REV,dataset_sha256=digest,split='test',token_ids_sha256=hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest(),native_configured_threads=None if native is None else native.threads,native_residual_routes=stats,logit_projection_policy=('cached_decode' if a.arm in ('native-residual','native-blas') else 'selected_range') if selected_logits is not None else 'all_logits',source_sha256=hashlib.sha256((root/'source.json').read_bytes()).hexdigest(),tokenizer_model=source['path'],model_revision=source['revision'],arm=a.arm,full_test_split=ids.shape[1]==corpus_tokens,corpus_tokens=corpus_tokens,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**metrics)),flush=True)
if __name__=='__main__':main()
