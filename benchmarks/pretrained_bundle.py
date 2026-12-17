"""Offline export and fresh-process restore of all eligible pretrained linears.

Only the two pinned models are supported by this pilot. The packed arm reads
configuration/tokenizer and the Axiom bundle, not original dense projection
weights. Export calibration is deliberately outside the resource comparison.
"""
import argparse,json,math,os,time,statistics
from pathlib import Path
import torch
from pretrained_mixed import MODELS,TRAIN,ADMISSION,EVAL
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.model_bundle import save_bundle,load_bundle

def rss():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):return int(line.split()[1])
    return None

def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file,load_file
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--arm',choices=('prepare','dense','packed','tiled','prefill','int8'),required=True);p.add_argument('--path',required=True);p.add_argument('--library',required=True);args=p.parse_args()
    name,rev=MODELS[args.model];root=Path(args.path)
    # Packed restore is offline and does not request the source weight files.
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    if args.arm=='prepare':
        root.mkdir(parents=True,exist_ok=True)
        path=snapshot_download(name,revision=rev,allow_patterns=['*.json','*.safetensors','*.model','*.txt'])
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
        model.config.save_pretrained(root/'config')
        (root/'source.json').write_text(json.dumps({'path':path,'revision':rev}),encoding='utf-8')
        def tokens(texts):return [tok(t,return_tensors='pt',truncation=True,max_length=32).input_ids for t in texts]
        train,admission,ev=map(tokens,(TRAIN,ADMISSION,EVAL))
        selected={n:l for n,l in model.named_modules() if type(l) is torch.nn.Linear and l is not model.get_output_embeddings() and l.weight.numel()<=4000000 and max(sum(x.numel() for x in train),sum(x.numel() for x in admission))*l.weight.numel()<=200000000}
        if not selected or len(selected)>256:raise ValueError('eligible projection count')
        def capture(seqs):
            inputs={n:[] for n in selected};handles=[]
            def hook(n):
                def run(m,a):inputs[n].append(a[0].detach().reshape(-1,a[0].shape[-1]).clone())
                return run
            try:
                for n,l in selected.items():handles.append(l.register_forward_pre_hook(hook(n)))
                with torch.inference_mode():
                    for x in seqs:model(input_ids=x,use_cache=False)
            finally:
                for h in handles:h.remove()
            return {n:torch.cat(v) for n,v in inputs.items()}
        a,b=capture(train),capture(admission);plans={}
        for n,l in selected.items():
            plan=MixedLinear(l.weight.detach(),a[n],b[n],atol=.03,rtol=.03)
            if plan._dense is None:plans[n]=plan
        if not plans:raise RuntimeError('no compressed projections')
        save_bundle(model,plans,root/'bundle')
        fixture={f'x{i}':x for i,x in enumerate(ev)}
        with torch.inference_mode():
            for i,x in enumerate(ev):fixture[f'y{i}']=model(input_ids=x,use_cache=False).logits.detach().contiguous().clone()
        save_file(fixture,str(root/'fixture.safetensors'))
        print(json.dumps(dict(arm='prepare',model=name,revision=rev,eligible=len(selected),compressed=len(plans),selected_dense_bytes=sum(selected[n].weight.numel()*4 for n in plans),selected_packed_bytes=sum(p.storage_bytes for p in plans.values()))),flush=True);return
    start=rss();t=time.perf_counter_ns()
    if args.arm=='dense':
        source=json.loads((root/'source.json').read_text())
        model=AutoModelForCausalLM.from_pretrained(source['path'],local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    else:
        from accelerate import init_empty_weights
        config=AutoConfig.from_pretrained(root/'config',local_files_only=True,trust_remote_code=False)
        def factory():
            with init_empty_weights(include_buffers=False):
                return AutoModelForCausalLM.from_config(config,trust_remote_code=False,torch_dtype=torch.float32)
        model=load_bundle(factory,root/'bundle',args.library,max_rows=32,kernel=args.arm if args.arm in ('tiled','prefill','int8') else 'batch')
        model.tie_weights()
    load_ms=(time.perf_counter_ns()-t)/1e6;after=rss();fixture=load_file(str(root/'fixture.safetensors'))
    ts=[];correct=total=0;nll=0.;max_error=0.
    with torch.inference_mode():
        for i in range(len(fixture)//2):
            x,y=fixture[f'x{i}'],fixture[f'y{i}'];z=model(input_ids=x,use_cache=False).logits
            if not torch.isfinite(z).all().item():raise RuntimeError('nonfinite logits')
            max_error=max(max_error,float((z-y).abs().max()));correct+=int((z[:,:-1].argmax(-1)==y[:,:-1].argmax(-1)).sum());total+=x.numel()-1
            nll+=float(torch.nn.functional.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),x[:,1:].reshape(-1),reduction='sum'))
            for _ in range(3):
                t=time.perf_counter_ns();model(input_ids=x,use_cache=False);ts.append(time.perf_counter_ns()-t)
    decode=[];dc=dn=0;dnll=0.
    with torch.inference_mode():
        for i in range(len(fixture)//2):
            x,y=fixture[f'x{i}'],fixture[f'y{i}']
            prefix=model(input_ids=x[:,:8],use_cache=True);cache=prefix.past_key_values
            if cache is None:raise RuntimeError('missing cache')
            for j in range(8,min(x.shape[1]-1,16)):
                t=time.perf_counter_ns();z=model(input_ids=x[:,j:j+1],past_key_values=cache,use_cache=True);decode.append(time.perf_counter_ns()-t);cache=z.past_key_values
                logit=z.logits[:,-1];dc+=int((logit.argmax(-1)==y[:,j].argmax(-1)).sum());dn+=1
                dnll+=float(torch.nn.functional.cross_entropy(logit,x[:,j+1]))
    if not decode:raise RuntimeError('empty cached evaluation')
    print(json.dumps(dict(median_decode_ms=statistics.median(decode)/1e6,decode_samples=len(decode),decode_top1_agreement=dc/dn,decode_nll=dnll/dn,arm=args.arm,model=name,revision=rev,load_ms=load_ms,rss_before_kib=start,rss_after_load_kib=after,rss_after_inference_kib=rss(),median_prefill_ms=statistics.median(ts)/1e6,top1_agreement=correct/total,perplexity=math.exp(min(nll/total,700)),evaluated_tokens=total,max_logit_error=max_error,bundle_bytes=sum(f.stat().st_size for f in (root/'bundle').glob('*')) if args.arm in ('packed','tiled','prefill','int8') else None)),flush=True)
if __name__=='__main__':main()
