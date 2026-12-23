"""Pinned Pythia-1B transformer-body compression and isolated model restore.

All supported non-output linear modules are exported in bounded row shards.
Embeddings, output head, normalization and unadmitted rows remain dense.
"""
import argparse,json,math,resource,statistics,time,re,hashlib
from pathlib import Path
import torch
from billion_model import MODEL,REVISION
from pretrained_mixed import TRAIN,ADMISSION,EVAL
from pretrained_decode import measure
from axiom_gtc.sharded_bundle import export_sharded,restore_sharded

def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig
    from huggingface_hub import snapshot_download
    from axiom_gtc.download_retry import retry_download
    from safetensors.torch import save_file,load_file
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=('prepare','dense','packed','int8'),required=True);p.add_argument('--path',required=True);p.add_argument('--library',required=True);p.add_argument('--threads',type=int,default=2);p.add_argument('--joint-vocab',action='store_true');p.add_argument('--vocab-bits',type=int,choices=(8,16),default=8);p.add_argument('--body-precision',choices=('standard','mixed16','int16','adaptive'),default='standard');p.add_argument('--body-atol',type=float,default=.03);p.add_argument('--body-rtol',type=float,default=.03);p.add_argument('--model-id',default=MODEL);p.add_argument('--revision',default=REVISION);p.add_argument('--parameter-cap',type=int,default=2_000_000_000);args=p.parse_args()
    if not all(math.isfinite(z) and 0<=z<=.1 for z in (args.body_atol,args.body_rtol)) or not 1<=args.threads<=8 or not re.fullmatch(r'[0-9a-f]{40}',args.revision) or not 1_000_000_000<=args.parameter_cap<=8_000_000_000:raise ValueError('benchmark budget or unpinned revision')
    torch.set_num_threads(args.threads);torch.set_float32_matmul_precision('highest');root=Path(args.path)
    if args.arm=='prepare':
        root.mkdir(parents=True,exist_ok=True)
        path=retry_download(snapshot_download,args.model_id,revision=args.revision,allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
        model.config.save_pretrained(root/'config')
        params=sum(p.numel() for p in model.parameters())
        if params>args.parameter_cap:raise ValueError('model parameter cap')
        (root/'source.json').write_text(json.dumps(dict(path=path,model=args.model_id,revision=args.revision,parameters=params,compression_policy=dict(body_precision=args.body_precision,vocab_bits=args.vocab_bits,body_atol=args.body_atol,body_rtol=args.body_rtol,joint_vocab=args.joint_vocab))),encoding='utf-8')
        def tokens(texts,limit):return [tok(t,return_tensors='pt',truncation=True,max_length=limit).input_ids for t in texts]
        train=tokens(TRAIN[:1],16);admission=tokens(ADMISSION[:1],16);ev=tokens(EVAL,24)
        if any(x.numel()<17 for x in ev):raise ValueError('evaluation prompt too short')
        selected={n:l for n,l in model.named_modules() if type(l) is torch.nn.Linear and l is not model.get_output_embeddings()}
        def capture(seqs):
            out={n:[] for n in selected};handles=[]
            def hook(n):
                def run(m,a):out[n].append(a[0].detach().reshape(-1,a[0].shape[-1]).clone())
                return run
            try:
                for n,l in selected.items():handles.append(l.register_forward_pre_hook(hook(n)))
                with torch.no_grad():
                    for x in seqs:model(input_ids=x,use_cache=False)
            finally:
                for h in handles:h.remove()
            return {n:torch.cat(v) for n,v in out.items()}
        a,b=capture(train),capture(admission)
        info=export_sharded(model,{n:(a[n],b[n]) for n in selected},root/'bundle',compress_vocab=args.joint_vocab,vocab_bits=args.vocab_bits,atol=args.body_atol,rtol=args.body_rtol,adaptive=args.body_precision=='adaptive',precision_ladder={'adaptive':(8,16,32),'standard':(4,8,32),'mixed16':(4,8,16,32),'int16':(16,32)}[args.body_precision])
        save_file({f'x{i}':x for i,x in enumerate(ev)},str(root/'fixture.safetensors'))
        print(json.dumps(dict(arm='prepare',model=args.model_id,revision=args.revision,parameters=params,selected_parameter_fraction=info['selected_dense_bytes']/4/params,**info)),flush=True);return
    source=json.loads((root/'source.json').read_text());t=time.perf_counter_ns()
    if source.get('model',MODEL)!=args.model_id or source['revision']!=args.revision or source['parameters']>args.parameter_cap:raise ValueError('source revision or parameter mismatch')
    if args.arm=='dense':
        model=AutoModelForCausalLM.from_pretrained(source['path'],local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    else:
        from accelerate import init_empty_weights
        config=AutoConfig.from_pretrained(root/'config',local_files_only=True,trust_remote_code=False)
        def factory():
            with init_empty_weights(include_buffers=False):
                return AutoModelForCausalLM.from_config(config,trust_remote_code=False,torch_dtype=torch.float32)
        model=restore_sharded(factory,root/'bundle',args.library,kernel='int8' if args.arm=='int8' else 'prefill')
        if not args.joint_vocab:model.tie_weights()
    load_ms=(time.perf_counter_ns()-t)/1e6
    f=load_file(str(root/'fixture.safetensors'));ev=[f[f'x{i}'] for i in range(len(f))]
    metrics,logits=measure(model,ev,8,2);targets=torch.cat([x[0,9:17] for x in ev])
    metrics['nll']=float(torch.nn.functional.cross_entropy(logits,targets))
    if args.arm=='dense':save_file({'logits':logits.contiguous()},str(root/'reference.safetensors'))
    else:
        ref=load_file(str(root/'reference.safetensors'))['logits']
        metrics['top1_agreement']=float((logits.argmax(-1)==ref.argmax(-1)).float().mean());metrics['max_logit_error']=float((logits-ref).abs().max())
    routes={}
    for mod in model.modules():
        for k,v in getattr(mod,'route_counts',{}).items():routes[k]=routes.get(k,0)+v
    print(json.dumps(dict(source_sha256=hashlib.sha256((root/'source.json').read_bytes()).hexdigest(),fixture_sha256=hashlib.sha256((root/'fixture.safetensors').read_bytes()).hexdigest(),activation_routes=routes,arm=args.arm,model=args.model_id,revision=args.revision,parameters=source['parameters'],load_ms=load_ms,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,distinct_positions=targets.numel(),metrics=metrics,bundle_bytes=sum(f.stat().st_size for f in (root/'bundle').glob('*')) if args.arm in ('packed','int8') else None)),flush=True)
if __name__=='__main__':main()
