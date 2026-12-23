"""Pinned public or local pretrained partial-projection smoke, CPU only.

Compare identical quantized weights and activation arithmetic on a fixed
subset of real model projections. No remote model code. Not a serving,
full-model quantization, or held-out corpus accuracy benchmark.
"""
import argparse,json,math,statistics,time,resource,random
import torch
from axiom_gtc.hybrid_neural import calibrate_hybrid_int4
from axiom_gtc.hybrid_plan import ReusableProjection

MODEL='HuggingFaceTB/SmolLM2-135M'
REVISION='4e53f736cbb20a9a0f56b4c4bf378d9f306ff915'
TEXT=("A river moves slowly through the valley, carrying water from the hills "
      "to the sea. Along the banks, small trees provide shelter for birds. "
      "Scientists measure changes in the flow to understand seasonal weather patterns. "
      "A careful experiment compares observations with a mathematical prediction.")

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--library',required=True);p.add_argument('--model')
    p.add_argument('--download-public',action='store_true');p.add_argument('--text')
    p.add_argument('--tokens',type=int,default=32);p.add_argument('--layers',type=int,default=4)
    args=p.parse_args()
    if not 4<=args.tokens<=128 or not 1<=args.layers<=16 or bool(args.model)==args.download_public:raise ValueError('choose local model OR pinned public checkpoint; bounded tokens/layers')
    if args.download_public:
        from huggingface_hub import snapshot_download
        from axiom_gtc.download_retry import retry_download
        model_path=retry_download(snapshot_download,MODEL,revision=REVISION,allow_patterns=['*.json','*.safetensors','*.model','*.txt'])
    else:model_path=args.model
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(1);generator=torch.Generator().manual_seed(631)
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    parameter_count=sum(p.numel() for p in model.parameters())
    text=TEXT
    if args.text:
        with open(args.text,encoding='utf-8') as f:text=f.read(1000000)
    ids=tok(text,return_tensors='pt',truncation=True,max_length=args.tokens).input_ids
    rows=ids.shape[1]
    if rows<4:raise ValueError('insufficient input tokens')
    selected=[];plans=[]
    class QuantLinear(torch.nn.Module):
        def __init__(self,layer,plan,scale):
            super().__init__();self.plan=plan;self.scale=scale;self.n=layer.in_features
            self.register_buffer('bias',None if layer.bias is None else layer.bias.detach().clone())
        def forward(self,x):
            shape=x.shape;s=max(float(x.abs().max().item())/127,1e-12)
            q=torch.round(x/s).clamp(-127,127).to(torch.int8).reshape(-1,self.n)
            z=(self.plan.apply(q).double()*(s*self.scale)).float().reshape(*shape[:-1],-1)
            return z if self.bias is None else z+self.bias
    try:
        for name,layer in list(model.named_modules()):
            if len(selected)==args.layers:break
            if type(layer) is not torch.nn.Linear or layer is model.get_output_embeddings():continue
            n,o=layer.in_features,layer.out_features
            if n>65536 or n*o>4000000 or rows*n*o>200000000:continue
            w=layer.weight.detach();scale=max(float(w.abs().max().item())/7,1e-12);q=torch.round(w/scale).clamp(-8,7).to(torch.int8)
            a,b=[torch.randint(-127,128,(rows,n),dtype=torch.int8,generator=generator) for _ in range(2)]
            t=time.perf_counter_ns();hy,ev=calibrate_hybrid_int4(q,a,b,library=args.library,rounds=3,include_factor=True);setup=time.perf_counter_ns()-t
            plans.append(hy);pt=ReusableProjection(q,strategy='torch');plans.append(pt)
            parent,_,key=name.rpartition('.');selected.append((model.get_submodule(parent),key,layer,QuantLinear(layer,pt,scale),QuantLinear(layer,hy,scale),{'name':name,'shape':[o,n],'route':hy.route,'torch_bytes':pt.storage_bytes,'hybrid_bytes':hy.storage_bytes,'calibration_ms':setup/1e6}))
        if not selected:raise RuntimeError('no eligible pretrained projections')
        def install(arm):
            for parent,key,base,pt,hy,_ in selected:setattr(parent,key,(base,pt,hy)[arm])
        def run(arm):
            install(arm)
            return model(input_ids=ids,use_cache=False).logits
        with torch.inference_mode():
            refs=[run(i) for i in range(3)]
            torch.testing.assert_close(refs[1],refs[2],rtol=0,atol=0)
            samples=[[],[],[]];rng=random.Random(631)
            for _ in range(7):
                order=[0,1,2];rng.shuffle(order)
                for i in order:
                    t=time.perf_counter_ns();z=run(i);samples[i].append(time.perf_counter_ns()-t)
                    torch.testing.assert_close(z,refs[i],rtol=1e-5,atol=1e-6)
            metrics=[]
            for name,z,ts in zip(('fp32','torch_int4_values','hybrid_int4_values'),refs,samples):
                nll=torch.nn.functional.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),ids[:,1:].reshape(-1)).item()
                metrics.append({'route':name,'median_ms':statistics.median(ts)/1e6,'nll':nll,'perplexity':math.exp(min(nll,700)),'top1_agreement_fp32':float((z[:,:-1].argmax(-1)==refs[0][:,:-1].argmax(-1)).float().mean()),'max_logit_error_fp32':float((z-refs[0]).abs().max())})
        print(json.dumps({'model':MODEL if args.download_public else str(args.model),'revision':REVISION if args.download_public else None,'parameters':parameter_count,'tokens':rows,'partial_quantization':True,'matched_quantized_logits':True,'metrics':metrics,'layers':[x[-1] for x in selected],'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'torch':torch.__version__,'threads':1}),flush=True)
    finally:
        for parent,key,base,pt,hy,_ in selected:setattr(parent,key,base)
        for plan in plans:plan.close()
if __name__=='__main__':main()
