"""Pinned pretrained cached decode A/B; teacher-forced fixed token inputs.

Calibration and admission prompts are disjoint from EVAL. The two compressed
arms share the exact same MixedLinear plans. Prefill is timed separately.
This is a partial-projection experiment, not full-model quantization.
"""
import argparse,json,statistics,time
import torch
from pretrained_mixed import MODELS,TRAIN,ADMISSION,EVAL,MixedModule
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.mixed_decode import NativeMixedDecode
from axiom_gtc.packed_batch import PackedBatch

EXTENDED=(
    "A railway engineer examines the timetable and checks that trains have enough time to stop at each station along the route.",
    "The orchestra rehearses the final movement several times before the conductor asks the musicians to change the tempo slightly.",
    "During a long winter, the community stores food and repairs buildings while preparing for the warmer days of spring.",
    "An accountant compares the monthly invoices with the bank statements and writes a report about the differences in the records.",
    "A software developer checks a small program against several examples before asking colleagues to review the design and test results.",
    "The museum displays objects from different periods and explains how everyday materials changed as new manufacturing methods developed.",
    "Scientists collect water samples from different locations and carefully label each container before returning to the laboratory for analysis.",
    "A gardener observes the leaves and roots of several plants to understand how light and temperature affect their growth over time.",
    "The city council discusses improvements to public transportation and invites residents to describe their experiences with the existing bus routes.",
)


def measure(model,seqs,steps,rounds):
    samples=[];outputs=None;prefill=[]
    with torch.inference_mode():
        for i in range(rounds+1):
            logits=[]
            for ids in seqs:
                prefix=ids[:,:8]
                t=time.perf_counter_ns()
                result=model(input_ids=prefix,use_cache=True)
                pre=time.perf_counter_ns()-t
                cache=result.past_key_values
                if cache is None:raise RuntimeError('model returned no KV cache')
                if i:prefill.append(pre)
                for j in range(steps):
                    token=ids[:,8+j:9+j]
                    t=time.perf_counter_ns()
                    result=model(input_ids=token,past_key_values=cache,use_cache=True)
                    dt=time.perf_counter_ns()-t
                    cache=result.past_key_values
                    if cache is None:raise RuntimeError('missing incremental cache')
                    if i:samples.append(dt)
                    if i==0:logits.append(result.logits[:,-1,:].clone())
            if i==0:outputs=torch.cat(logits)
    if not torch.isfinite(outputs).all().item():raise RuntimeError('nonfinite logits')
    return {'median_decode_ms':statistics.median(samples)/1e6,
            'median_prefill_ms':statistics.median(prefill)/1e6,
            'decode_samples':len(samples)},outputs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--library',required=True)
    p.add_argument('--local')
    p.add_argument('--extended',action='store_true')
    p.add_argument('--layers',type=int,default=4)
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--rounds',type=int,default=3)
    args=p.parse_args()
    if not 1<=args.layers<=16 or not 1<=args.steps<=16 or not 1<=args.rounds<=10:
        raise ValueError('benchmark bounds')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download
    name,rev=MODELS[args.model]
    path=args.local or snapshot_download(name,revision=rev,allow_patterns=['*.json','*.safetensors','*.model','*.txt'])
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    def tokens(texts):
        return [tok(t,return_tensors='pt',truncation=True,max_length=32).input_ids for t in texts]
    train,admission,ev=map(tokens,(TRAIN,ADMISSION,EVAL+EXTENDED if args.extended else EVAL))
    if any(x.numel()<8+args.steps+int(args.extended) for x in ev):raise ValueError('evaluation prompt too short for decode')
    selected=[]
    for n,l in model.named_modules():
        if len(selected)==args.layers:break
        if type(l) is torch.nn.Linear and l is not model.get_output_embeddings() and l.weight.numel()<=4000000 and 64*l.weight.numel()<=200000000:
            parent,_,key=n.rpartition('.')
            selected.append((n,model.get_submodule(parent),key,l))
    if not selected:raise RuntimeError('no eligible projections')
    def capture(ids):
        inputs={n:[] for n,_,_,_ in selected};handles=[]
        def make(n):
            def hook(mod,args):
                inputs[n].append(args[0].detach().reshape(-1,args[0].shape[-1]).clone())
            return hook
        try:
            for n,_,_,l in selected:handles.append(l.register_forward_pre_hook(make(n)))
            with torch.inference_mode():
                for x in ids:model(input_ids=x,use_cache=False)
        finally:
            for h in handles:h.remove()
        return {n:torch.cat(v) for n,v in inputs.items()}
    a,b=capture(train),capture(admission)
    plans={};records=[]
    for n,parent,key,l in selected:
        plan=MixedLinear(l.weight.detach(),a[n],b[n],atol=.03,rtol=.03)
        plans[n]=(MixedModule(l,plan),MixedModule(l,NativeMixedDecode(plan,args.library)))
        if args.extended:plans[n]+=(MixedModule(l,PackedBatch(plan,args.library,max_rows=32)),)
        records.append(dict(name=n,shape=list(l.weight.shape),counts=plan.counts,fp32_bytes=l.weight.numel()*4,compressed_bytes=plan.storage_bytes))
    if not any(r['counts'].get(4,0) or r['counts'].get(8,0) for r in records):
        raise RuntimeError('no packed rows admitted')
    del a,b
    metrics={};logits={}
    arms=('fp32','expanded','packed','batched') if args.extended else ('fp32','expanded','packed')
    for arm in arms:
        for n,parent,key,l in selected:
            setattr(parent,key,l if arm=='fp32' else plans[n][arms.index(arm)-1])
        metrics[arm],logits[arm]=measure(model,ev,args.steps,args.rounds)
    for arm in arms[1:]:
        for base in ('fp32','expanded'):
            a,b=logits[arm],logits[base]
            metrics[arm][base+'_max_logit_error']=float((a-b).abs().max())
            metrics[arm][base+'_top1_agreement']=float((a.argmax(-1)==b.argmax(-1)).float().mean())
    if args.extended:
        targets=torch.cat([x[0,9:9+args.steps] for x in ev])
        for arm in arms:metrics[arm]['teacher_forced_nll']=float(torch.nn.functional.cross_entropy(logits[arm],targets))
    print(json.dumps(dict(model=name,revision=rev if not args.local else None,torch=torch.__version__,layers=records,
        metrics=metrics,steps=args.steps,prompts=len(ev),rounds=args.rounds,teacher_forced=True,partial_quantization=True,
        expanded_to_packed_decode_speedup=metrics['expanded']['median_decode_ms']/metrics['packed']['median_decode_ms'],
        fp32_to_packed_decode_speedup=metrics['fp32']['median_decode_ms']/metrics['packed']['median_decode_ms'])),flush=True)
if __name__=='__main__':main()
