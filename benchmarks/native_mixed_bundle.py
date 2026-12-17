"""Native mixed bundle evaluation against the exact saved dense fixture.
Separate process peak RSS; matched prefill emits every prompt logit.
"""
import argparse,json,resource,statistics,time,hashlib
from pathlib import Path
import numpy as np
import torch
from axiom_gtc.native_neox import NativeNeoX
def main():
    from transformers import AutoConfig
    from safetensors.torch import load_file
    p=argparse.ArgumentParser();p.add_argument('--path',required=True);p.add_argument('--library',required=True);p.add_argument('--rounds',type=int,default=2);p.add_argument('--threads',type=int,default=2);p.add_argument('--residual-atol',type=float,default=0);p.add_argument('--residual-prefill',action='store_true');p.add_argument('--blas-prefill',action='store_true');a=p.parse_args()
    if not 1<=a.rounds<=10 or not 1<=a.threads<=8:raise ValueError('round budget')
    root=Path(a.path);src=json.loads((root/'source.json').read_text());config=AutoConfig.from_pretrained(root/'config',local_files_only=True,trust_remote_code=False)
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision('highest')
    t=time.perf_counter_ns();op=NativeNeoX.from_bundle(config,root/'bundle',a.library,capacity=32,threads=a.threads)
    if a.blas_prefill:op.enable_blas_prefill()
    if a.residual_atol:op.enable_residual(a.residual_atol,prefill=a.residual_prefill)
    load=(time.perf_counter_ns()-t)/1e6
    f=load_file(str(root/'fixture.safetensors'));seqs=[f[f'x{i}'][0].numpy() for i in range(len(f))]
    ref=load_file(str(root/'reference.safetensors'))['logits'];targets=torch.from_numpy(np.concatenate([x[9:17] for x in seqs]))
    pre=[];dec=[];outputs=[]
    try:
        for i in range(a.rounds+1):
            for x in seqs:
                op.reset();t=time.perf_counter_ns();op.run(x[:8]);pns=time.perf_counter_ns()-t
                if i:pre.append(pns)
                for j in range(8,16):
                    t=time.perf_counter_ns();z=op.run(x[j:j+1],last_only=True);dns=time.perf_counter_ns()-t
                    if i:dec.append(dns)
                    else:outputs.append(torch.from_numpy(z))
        y=torch.cat(outputs);nll=float(torch.nn.functional.cross_entropy(y,targets))
        print(json.dumps(dict(kind='native_mixed_bundle',source_sha256=hashlib.sha256((root/'source.json').read_bytes()).hexdigest(),fixture_sha256=hashlib.sha256((root/'fixture.safetensors').read_bytes()).hexdigest(),model=src.get('model'),revision=src['revision'],parameters=src['parameters'],requested_threads=a.threads,native_threads=op.threads,residual_atol=a.residual_atol,residual_prefill=a.residual_prefill,blas_prefill=a.blas_prefill,blas_available=op.blas_available,residual_routes=op.residual_stats(),load_ms=load,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,logical_weight_bytes=op.weight_bytes,cache_bytes=op.cache_bytes,median_prefill_ms=statistics.median(pre)/1e6,median_decode_ms=statistics.median(dec)/1e6,decode_samples=len(dec),nll=nll,reference_nll=float(torch.nn.functional.cross_entropy(ref,targets)),top1_agreement=float((y.argmax(-1)==ref.argmax(-1)).float().mean()),max_logit_error=float((y-ref).abs().max()),distinct_positions=targets.numel())),flush=True)
    finally:op.close()
if __name__=='__main__':main()
