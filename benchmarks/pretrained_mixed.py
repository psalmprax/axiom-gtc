"""Pinned two-architecture partial weight-only quantization smoke.
Separate calibration, admission, and evaluation texts; not a corpus benchmark.
"""
import argparse,json,math,random,statistics,time
from pathlib import Path
import torch
from axiom_gtc.mixed_precision import MixedLinear

MODELS={'smol':('HuggingFaceTB/SmolLM2-135M','4e53f736cbb20a9a0f56b4c4bf378d9f306ff915'),
        'pythia':('EleutherAI/pythia-70m','a39f36b100fe8a5377810d56c3f4789b9c53ac42')}
TRAIN=("Farmers measure soil moisture before choosing when to irrigate. A sensor records each observation and a small computer summarizes the results.",
       "In a library, books are arranged by subject. Readers can find related ideas by following references between chapters.")
ADMISSION=("A telescope measures the positions of distant stars. Comparing observations from different nights reveals how apparent positions change.",
           "An engineer checks the voltage across a resistor and compares the measurement with the circuit model.")
EVAL=("The river flows through the city and reaches the sea. Several bridges connect the neighborhoods on opposite banks.",
      "A team of researchers compares two algorithms using the same inputs and reports both positive and negative results.",
      "When the weather becomes cold, birds search for food in sheltered places. Some species travel south for the winter.")

class MixedModule(torch.nn.Module):
    def __init__(self,layer,plan):
        super().__init__();self.plan=plan;self.n=layer.in_features
        self.register_buffer('bias',None if layer.bias is None else layer.bias.detach().clone())
    def forward(self,x):
        y=self.plan.apply(x.reshape(-1,self.n)).reshape(*x.shape[:-1],-1)
        return y if self.bias is None else y+self.bias

def evaluate(model,ids,rounds=5):
    with torch.inference_mode():
        ref=[model(input_ids=x,use_cache=False).logits for x in ids]
        ts=[]
        for _ in range(rounds):
            t=time.perf_counter_ns();z=[model(input_ids=x,use_cache=False).logits for x in ids];ts.append(time.perf_counter_ns()-t)
            for a,b in zip(ref,z):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        total=sum(x.numel()-1 for x in ids)
        loss=sum(torch.nn.functional.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),x[:,1:].reshape(-1),reduction='sum').item() for z,x in zip(ref,ids))/total
    return {'median_ms':statistics.median(ts)/1e6,'nll':loss,'perplexity':math.exp(min(loss,700)),'evaluated_tokens':total},ref

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--local');p.add_argument('--arm',choices=('compare','fp32','uniform','mixed'),default='compare');p.add_argument('--layers',type=int,default=4);p.add_argument('--tokens',type=int,default=32);args=p.parse_args()
    if not 1<=args.layers<=16 or not 8<=args.tokens<=64:raise ValueError('benchmark bounds')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download
    from axiom_gtc.download_retry import retry_download
    name,rev=MODELS[args.model]
    path=args.local or retry_download(snapshot_download,name,revision=rev,allow_patterns=['*.json','*.safetensors','*.model','*.txt'])
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    params=sum(p.numel() for p in model.parameters())
    def tokens(texts):
        out=[tok(s,return_tensors='pt',truncation=True,max_length=args.tokens).input_ids for s in texts]
        if any(x.numel()<2 for x in out):raise ValueError('insufficient tokens')
        return out
    train,admission,ev=map(tokens,(TRAIN,ADMISSION,EVAL))
    if args.arm=='fp32':
        metrics,_=evaluate(model,ev);print(json.dumps({'model':name,'revision':rev if not args.local else None,'parameters':params,'arm':'fp32','metrics':metrics,'layers':[]}),flush=True);return
    selected=[]
    for n,l in model.named_modules():
        if len(selected)==args.layers:break
        if type(l) is torch.nn.Linear and l is not model.get_output_embeddings() and l.weight.numel()<=4000000 and 2*args.tokens*l.weight.numel()<=200000000:
            parent,_,key=n.rpartition('.');selected.append((n,model.get_submodule(parent),key,l))
    if not selected:raise RuntimeError('no eligible pretrained linear layers')
    def capture(ids):
        inputs={n:[] for n,_,_,_ in selected};handles=[]
        def make(n):
            def hook(mod,args):inputs[n].append(args[0].detach().reshape(-1,args[0].shape[-1]).clone())
            return hook
        try:
            for n,_,_,l in selected:handles.append(l.register_forward_pre_hook(make(n)))
            with torch.inference_mode():
                for x in ids:model(input_ids=x,use_cache=False)
        finally:
            for h in handles:h.remove()
        return {n:torch.cat(v) for n,v in inputs.items()}
    a,b=capture(train),capture(admission);arms=('uniform','mixed') if args.arm=='compare' else (args.arm,);plans={};records=[]
    for n,parent,key,l in selected:
        info={'name':n,'shape':list(l.weight.shape),'fp32_bytes':l.weight.numel()*4};row={}
        for arm in arms:
            t=time.perf_counter_ns();plan=MixedLinear(l.weight.detach(),a[n],b[n],atol=1e6 if arm=='uniform' else .03,rtol=0 if arm=='uniform' else .03)
            if arm=='uniform' and plan.counts.get(4,0)!=l.out_features:raise RuntimeError('uniform INT4 admission failed')
            row[arm]=MixedModule(l,plan);info[arm]={'counts':plan.counts,'bytes':plan.storage_bytes,'setup_ms':(time.perf_counter_ns()-t)/1e6}
        plans[n]=row;records.append(info)
    def install(arm):
        for n,parent,key,l in selected:setattr(parent,key,l if arm=='fp32' else plans[n][arm])
    if args.arm=='compare':
        metrics={};outputs={}
        for arm in ('fp32','uniform','mixed'):
            install(arm);metrics[arm],outputs[arm]=evaluate(model,ev)
        for arm in arms:
            metrics[arm]['agreement']=sum(int((a[:,:-1].argmax(-1)==b[:,:-1].argmax(-1)).sum()) for a,b in zip(outputs[arm],outputs['fp32']))/metrics[arm]['evaluated_tokens']
            metrics[arm]['max_logit_error']=max(float((a-b).abs().max()) for a,b in zip(outputs[arm],outputs['fp32']))
    else:
        install(args.arm);selected.clear();l=None;plans.clear();a=b=None
        metrics,_=evaluate(model,ev)
    print(json.dumps({'model':name,'revision':rev if not args.local else None,'parameters':params,'arm':args.arm,'metrics':metrics,'layers':records,'partial_quantization':True,'evaluation_sequences':len(ev),'torch':torch.__version__}),flush=True)
if __name__=='__main__':main()
