"""Pinned Pythia-70M native full-model FP32/INT8 comparison, single sequence."""
import json,os,statistics,time
import numpy as np
import torch
from pretrained_mixed import MODELS, EVAL
from axiom_gtc.native_neox import NativeNeoX
def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download
    name,rev=MODELS['pythia'];root=snapshot_download(name,revision=rev,allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    torch.set_num_threads(1);m=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    x=tok(EVAL[0],return_tensors='pt',truncation=True,max_length=24).input_ids[0];ids=x.numpy();n=len(ids)
    if n<12:raise ValueError('prompt too short')
    lib=os.environ['GTC_NATIVE_LIBRARY'];arms={'native_fp32':NativeNeoX(m,lib,capacity=32),'native_int8':NativeNeoX(m,lib,bits=8,capacity=32),'native_int16':NativeNeoX(m,lib,bits=16,capacity=32),'native_mixed_vocab16':NativeNeoX(m,lib,bits=8,vocab_bits=16,capacity=32)}
    with torch.inference_mode():
        ref=m(x[None],use_cache=False).logits[0].numpy()
        results={}
        for name0,op in arms.items():
            z=op.run(ids);err=float(np.max(np.abs(z-ref)))
            if name0=='native_fp32':np.testing.assert_allclose(z,ref,atol=.003,rtol=.0003)
            results[name0]=dict(weight_bytes=op.weight_bytes,cache_bytes=op.cache_bytes,max_abs_error=err,top1_agreement=float((z.argmax(-1)==ref.argmax(-1)).mean()),nll=float(torch.nn.functional.cross_entropy(torch.from_numpy(z[:-1]),x[1:])))
        results['torch']=dict(weight_bytes=sum(p.numel()*p.element_size() for p in m.parameters()),nll=float(torch.nn.functional.cross_entropy(torch.from_numpy(ref[:-1]),x[1:])))
        def torch_prefill():return m(x[None],use_cache=False).logits
        def native_prefill(op):op.reset();return op.run(ids)
        routes={'torch':torch_prefill,**{k:(lambda op=op:native_prefill(op)) for k,op in arms.items()}}
        times={k:[] for k in routes};dec={k:[] for k in routes}
        for fn in routes.values():fn()
        for i in range(5):
            keys=list(routes)
            for k in keys[i%len(keys):]+keys[:i%len(keys)]:
                t=time.perf_counter_ns();routes[k]();times[k].append(time.perf_counter_ns()-t)
                if k=='torch':
                    cache=m(x[None,:8],use_cache=True).past_key_values
                    for j in range(8,n):
                        t=time.perf_counter_ns();y=m(x[None,j:j+1],past_key_values=cache,use_cache=True);dec[k].append(time.perf_counter_ns()-t);cache=y.past_key_values
                else:
                    op=arms[k];op.reset();op.run(ids[:8],last_only=True)
                    for j in range(8,n):
                        t=time.perf_counter_ns();op.run(ids[j:j+1],last_only=True);dec[k].append(time.perf_counter_ns()-t)
        for k,r in results.items():r.update(prefill_median_ns=statistics.median(times[k]),decode_median_ns=statistics.median(dec[k]))
    print(json.dumps(dict(kind='native_pretrained_neox',model=name,revision=rev,parameters=sum(p.numel() for p in m.parameters()),prompt_tokens=n,results=results,scope='single prompt, same process; logical weight bytes, not peak memory')),flush=True)
    for op in arms.values():op.close()
if __name__=='__main__':main()
