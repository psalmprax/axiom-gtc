"""Local-only CPU pretrained transformer experiment; no downloads.
Requires torch, transformers, safetensors, numpy and a local safe model.
Measures FP32 baseline vs weight-only INT4 + dynamic INT8 activations
using AXIOM native linear projections, with unchanged other operators.
"""
import argparse,json,time,statistics,resource,math
from pathlib import Path
import numpy as np
import torch
from axiom_gtc.neural_backend import pack_int4
from axiom_gtc.neural_parity import Packed4
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--library',required=True);p.add_argument('--model',required=True);p.add_argument('--text',required=True)
    p.add_argument('--tokens',type=int,default=128);p.add_argument('--threads',type=int,default=1);args=p.parse_args()
    if not 2<=args.tokens<=256 or not 1<=args.threads<=32:raise ValueError('benchmark bounds')
    if not Path(args.model).is_dir() or not Path(args.text).is_file():raise ValueError('local model and text required')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(args.threads)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval()
    with open(args.text,encoding='utf-8') as f:text=f.read(1000000)
    ids=tokenizer(text,return_tensors='pt',truncation=True,max_length=args.tokens).input_ids
    if ids.shape[1]<2:raise ValueError('at least two tokens required')
    def measure():
        times=[]
        with torch.inference_mode():
            model(input_ids=ids,use_cache=False)
            for _ in range(7):
                t=time.perf_counter_ns();logits=model(input_ids=ids,use_cache=False).logits;times.append(time.perf_counter_ns()-t)
            loss=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),ids[:,1:].reshape(-1))
        return {'median_ms':statistics.median(times)/1e6,'nll':loss.item(),'perplexity':math.exp(min(loss.item(),700)),'top1':logits[:,:-1].argmax(-1).cpu()},logits
    baseline,base=measure()
    class NativeLinear(torch.nn.Module):
        def __init__(self,layer):
            super().__init__();w=layer.weight.detach().cpu().numpy();self.scale=max(float(np.max(np.abs(w)))/7,1e-12);q=np.clip(np.rint(w/self.scale),-8,7).astype(np.int8)
            self.p=Packed4(args.library,pack_int4(q),w.shape[1]);self.features=w.shape[1]
            self.register_buffer('bias',None if layer.bias is None else layer.bias.detach().clone())
        def forward(self,x):
            a=x.detach().cpu().numpy();shape=a.shape;scale=max(float(np.max(np.abs(a)))/127,1e-12);q=np.clip(np.rint(a/scale),-127,127).astype(np.int8).reshape(-1,self.features)
            z=torch.from_numpy((self.p.apply(q)*(scale*self.scale)).astype(np.float32)).reshape(*shape[:-1],self.p.o)
            return z if self.bias is None else z+self.bias
    replaced=[];skipped=[];plans=[]
    try:
        for name,layer in list(model.named_modules()):
            if type(layer) is not torch.nn.Linear:continue
            # Keep output vocabulary layer unchanged, and avoid unbounded
            # execution; record all ineligible layers explicitly.
            n,o=layer.in_features,layer.out_features
            if layer is model.get_output_embeddings() or n>65536 or args.tokens*n*o>200000000 or args.tokens*o>10000000:
                skipped.append(name);continue
            try:new=NativeLinear(layer)
            except ValueError:skipped.append(name);continue
            parent,_,key=name.rpartition('.');setattr(model.get_submodule(parent),key,new)
            plans.append(new.p);replaced.append({'name':name,'float_weight_bytes':4*n*o,'packed_runtime_bytes':new.p.storage_bytes})
        if not replaced:raise RuntimeError('no eligible pretrained projections')
        # Remove loop references to original layer. Model may retain other
        # shared storage; payload is not total RSS or checkpoint size.
        layer=None
        quant,z=measure();agreement=float((baseline.pop('top1')==quant.pop('top1')).float().mean())
        print(json.dumps({'model':str(Path(args.model).resolve()),'tokens':ids.shape[1],'baseline':baseline,'quantized':quant,'top1_agreement':agreement,'max_logit_error':float((base-z).abs().max()),'replaced':replaced,'skipped':skipped,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'threads':args.threads}))
    finally:
        for p0 in plans:p0.close()
if __name__=='__main__':main()
