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
def windows(n, window, stride):
    """Emit (start, width, first scored row, scored count)."""
    prev = 1
    while prev < n:
        end = min(n, window if prev == 1 else prev + stride)
        start = max(0, end-window)
        yield start, end-start, prev-start-1, end-prev
        prev = end


def reference_score(z, target):
    flat = torch.from_numpy(z).flatten(0,1).double()
    loss = torch.nn.functional.cross_entropy(flat,torch.from_numpy(target).flatten(),reduction='sum')
    if not torch.isfinite(loss):
        raise ValueError('nonfinite reference loss')
    return float(loss),flat.argmax(-1).tolist()


def evaluate(model, ids, *, window=128, stride=64, selected_logits=None,
             batch_size=1, predictions=None, scorer=None):
    if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 2
            or not 1 <= stride < window <= 1024 or type(batch_size) is not int
            or not 1 <= batch_size <= 16):
        raise ValueError('evaluation window')
    from itertools import groupby, islice
    n = ids.shape[1]
    total = 0
    loss = 0.
    start = time.perf_counter_ns()
    with torch.inference_mode():
        for (width, first, k), group in groupby(windows(n, window, stride),
                                                key=lambda row: row[1:]):
            while chunk := list(islice(group, batch_size)):
                seqs = [ids[:,i:i+width] for i, *_ in chunk]
                x = seqs[0] if len(chunk) == 1 else torch.cat(seqs)
                if selected_logits is None:
                    z = model(input_ids=x, use_cache=False).logits[:,first:first+k]
                else:
                    z = selected_logits(x, first, k)
                if z.ndim != 3 or z.shape[:2] != (len(chunk), k):
                    raise ValueError('selected logits shape')
                target = x[:,first+1:first+1+k]
                if scorer is not None:
                    chunk_loss, top1 = scorer(z.numpy(), target.numpy())
                    loss += chunk_loss
                    if predictions is not None:
                        predictions.extend(top1)
                else:
                    # aminmax propagates NaN. Avoid multiple full-size mask tensors.
                    lo, hi = torch.aminmax(z)
                    if not math.isfinite(float(lo)) or not math.isfinite(float(hi)):
                        raise RuntimeError('nonfinite corpus logits')
                    if predictions is not None:
                        predictions.extend(z.argmax(-1).flatten().tolist())
                    loss += float(torch.nn.functional.cross_entropy(
                        z.reshape(-1, z.shape[-1]), target.reshape(-1), reduction='sum'))
                total += target.numel()
                del z
    if total != n-1:
        raise RuntimeError('incomplete target coverage')
    return dict(nll=loss/total, perplexity=math.exp(min(loss/total,700)),
                evaluated_tokens=total, elapsed_seconds=(time.perf_counter_ns()-start)/1e9,
                window=window, stride=stride, batch_size=batch_size)


class CorpusWorkspace:
    """One reusable output backing array; caller consumes each view immediately."""
    def __init__(self, native, arm, window, stride, batch_size):
        import numpy as np
        self.native, self.arm = native, arm
        rows = max(window-1, batch_size*stride)
        if rows*native.v > 20_000_000:
            raise ValueError("output budget")
        self.storage = np.empty((rows, native.v), np.float32)
        self.calls = 0
        self.logical_bytes = 0

    def __call__(self, x, first, count):
        op = self.native
        op.reset()
        # The final token is a target only. Never feed it into the decoder.
        tokens = x[:, :first+count].contiguous().numpy()
        out = self.storage[:len(tokens)*count].reshape(len(tokens), count, op.v)
        self.calls += 1
        self.logical_bytes += out.nbytes
        if self.arm == 'native-windows':
            op.windows(tokens, first, count, out=out)
        elif len(tokens) != 1:
            raise ValueError("batched arm required")
        elif self.arm in ('native-residual', 'native-blas'):
            op.run(tokens[0,:first+1], last_only=True, out=out[0,:1])
            for i in range(1, count):
                op.run(tokens[0,first+i:first+i+1], last_only=True, out=out[0,i:i+1])
        else:
            op.run_range(tokens[0], first, count, out=out[0])
        return torch.from_numpy(out)


def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from axiom_gtc.download_retry import retry_download
    import pyarrow.parquet as pq
    from axiom_gtc.model_bundle import load_bundle
    from axiom_gtc.sharded_bundle import restore_sharded
    p=argparse.ArgumentParser();p.add_argument('--path',required=True);p.add_argument('--library',required=True);p.add_argument('--arm',choices=('dense','packed','int8','native','native-residual','native-residual-prefill','native-blas','native-windows','dense-windows'),required=True);p.add_argument('--sharded',action='store_true');p.add_argument('--max-tokens',type=int,default=512);p.add_argument('--window',type=int,default=64);p.add_argument('--stride',type=int,default=32);p.add_argument('--threads',type=int,default=1);p.add_argument('--batch-size',type=int,default=1);a=p.parse_args()
    if not 1 <= a.stride < a.window <= 1024 or not 1 <= a.batch_size <= 16:
        raise ValueError("window budget")
    if a.batch_size > 1 and a.arm not in ('dense-windows','native-windows'):
        raise ValueError("unsupported batch")
    if a.arm == 'native-windows' and a.batch_size*a.window > 256:
        raise ValueError("native window capacity")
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
    if a.arm in ('dense','dense-windows'):
        model=AutoModelForCausalLM.from_pretrained(source['path'],local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    else:
        config=AutoConfig.from_pretrained(root/'config',local_files_only=True,trust_remote_code=False)
        def factory():
            with init_empty_weights(include_buffers=False):
                return AutoModelForCausalLM.from_config(config,trust_remote_code=False,torch_dtype=torch.float32)
        kernel='int8' if a.arm=='int8' else 'prefill'
        if a.arm.startswith('native'):
            from axiom_gtc.native_neox import NativeNeoX, blas_tile_rows
            native=NativeNeoX.from_bundle(config,root/'bundle',a.library,capacity=a.window*a.batch_size,threads=a.threads)
            if a.arm=='native-blas':native.enable_blas_prefill();native.enable_residual(.02)
            if a.arm=='native-residual':native.enable_residual(.02)
            if a.arm=='native-residual-prefill':native.enable_residual(.02,prefill=True)
            if a.arm == 'native-windows':
                native.enable_final_layer_pruning()
                native.enable_blas_prefill(tile_rows=blas_tile_rows(native.projection_width))
            elif a.arm == 'native':
                native.enable_final_layer_pruning()
            model = None
            selected_logits = CorpusWorkspace(native, a.arm, a.window, a.stride, a.batch_size)
        elif a.sharded:
            model=restore_sharded(factory,root/'bundle',a.library,kernel=kernel)
            if 'vocab' not in json.loads((root/'bundle'/'manifest.json').read_text()):model.tie_weights()
        else:
            model=load_bundle(factory,root/'bundle',a.library,kernel=kernel);model.tie_weights()
    predictions=[]
    if a.arm == 'dense-windows':
        # The baseline also projects only the scored rows.
        def selected_logits(input_ids, first, count):
            rows = torch.arange(first,first+count)
            return model(input_ids=input_ids[:,:first+count].contiguous(),
                         logits_to_keep=rows,use_cache=False).logits
    try:metrics=evaluate(model,ids,window=a.window,stride=a.stride,selected_logits=selected_logits,batch_size=a.batch_size,predictions=predictions)
    finally:
        stats=None if native is None else native.residual_stats()
        if native is not None:
            try:
                capacity = native.buffer_capacity_bytes()
            finally:
                native.close()
    if native is not None:
        metrics.update(native_bytes=capacity, output_allocations=1,
                       output_capacity_bytes=selected_logits.storage.nbytes,
                       output_writes=selected_logits.calls,
                       output_bytes_written=selected_logits.logical_bytes)
    if a.sharded:
        # Keep token-level predictions out of CI logs. Bind to the exact receipt.
        import numpy as np
        data = np.asarray(predictions, dtype='<i4').tobytes()
        (root / f'predictions-{a.arm}.bin').write_bytes(data)
        metrics['prediction_sha256'] = hashlib.sha256(data).hexdigest()
    print(json.dumps(dict(threads=a.threads,dataset=DATASET,dataset_revision=REV,dataset_sha256=digest,split='test',token_ids_sha256=hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest(),native_configured_threads=None if native is None else native.threads,native_residual_routes=stats,logit_projection_policy=('cached_decode' if a.arm in ('native-residual','native-blas') else ('independent_windows' if a.arm=='native-windows' else 'selected_range')) if selected_logits is not None else 'all_logits',source_sha256=hashlib.sha256((root/'source.json').read_bytes()).hexdigest(),tokenizer_model=source['path'],model_revision=source['revision'],arm=a.arm,full_test_split=ids.shape[1]==corpus_tokens,corpus_tokens=corpus_tokens,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**metrics)),flush=True)
if __name__=='__main__':main()
