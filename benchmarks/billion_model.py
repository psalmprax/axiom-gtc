"""H39 pinned billion-parameter CPU pilot, selected projections only."""
import argparse,json,math,os,resource,time
import torch
from pretrained_mixed import TRAIN,ADMISSION,EVAL
from pretrained_decode import measure
from axiom_gtc.mixed_precision import MixedLinear
from axiom_gtc.packed_tiled import PackedTiled

MODEL='EleutherAI/pythia-1b'
REVISION='f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2'

class BlockPacked(torch.nn.Module):
    def __init__(self,layer,a,b,lib):
        super().__init__();self.n=layer.in_features
        self.register_buffer('bias',None if layer.bias is None else layer.bias.detach().clone())
        chunk=max(1,min(4000000//self.n,200000000//(self.n*max(a.shape[0],b.shape[0]))))
        self.plans=[PackedTiled(MixedLinear(w.detach(),a,b,atol=.03,rtol=.03),lib) for w in layer.weight.split(chunk)]
        self.storage_bytes=sum(p.plan.storage_bytes for p in self.plans)
    def forward(self,x):
        y=torch.cat([p.apply(x.reshape(-1,self.n)) for p in self.plans],dim=-1).reshape(*x.shape[:-1],-1)
        return y if self.bias is None else y+self.bias

def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download
    from axiom_gtc.download_retry import retry_download
    p=argparse.ArgumentParser();p.add_argument('--library',required=True);p.add_argument('--local');p.add_argument('--layers',type=int,default=4);p.add_argument('--threads',type=int,default=2);p.add_argument('--rounds',type=int,default=2);args=p.parse_args()
    if not 1<=args.layers<=8 or not 1<=args.threads<=8 or not 1<=args.rounds<=5:raise ValueError('large pilot budget')
    torch.set_num_threads(args.threads);torch.set_float32_matmul_precision('highest')
    path=args.local or retry_download(snapshot_download,MODEL,revision=REVISION,allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    params=sum(p.numel() for p in m.parameters())
    if not 900_000_000<=params<=2_000_000_000:raise ValueError('expected billion-parameter model')
    def tokens(texts):return [tok(t,return_tensors='pt',truncation=True,max_length=24).input_ids for t in texts]
    train,admission,ev=map(tokens,(TRAIN,ADMISSION,EVAL))
    if any(x.numel()<17 for x in ev):raise ValueError('evaluation prompt too short')
    selected=[]
    for n,l in m.named_modules():
        if len(selected)==args.layers:break
        if type(l) is torch.nn.Linear and l is not m.get_output_embeddings() and l.weight.numel()<=25000000:
            parent,_,key=n.rpartition('.');selected.append((n,m.get_submodule(parent),key,l))
    if not selected:raise ValueError('no eligible projections')
    def capture(seqs):
        out={n:[] for n,_,_,_ in selected};handles=[]
        def hook(n):
            def run(mod,a):out[n].append(a[0].detach().reshape(-1,a[0].shape[-1]).clone())
            return run
        try:
            for n,_,_,l in selected:handles.append(l.register_forward_pre_hook(hook(n)))
            with torch.inference_mode():
                for x in seqs:m(input_ids=x,use_cache=False)
        finally:
            for h in handles:h.remove()
        return {n:torch.cat(v) for n,v in out.items()}
    a,b=capture(train),capture(admission)
    base,ref=measure(m,ev,8,args.rounds);records=[]
    for n,parent,key,l in selected:
        op=BlockPacked(l,a[n],b[n],args.library);records.append(dict(name=n,shape=list(l.weight.shape),fp32_bytes=l.weight.numel()*4,packed_bytes=op.storage_bytes));setattr(parent,key,op)
    selected.clear();l=None;del a,b
    packed,out=measure(m,ev,8,args.rounds)
    targets=torch.cat([x[0,9:17] for x in ev])
    base['nll']=float(torch.nn.functional.cross_entropy(ref,targets));packed['nll']=float(torch.nn.functional.cross_entropy(out,targets))
    packed['top1_agreement']=float((out.argmax(-1)==ref.argmax(-1)).float().mean());packed['max_logit_error']=float((out-ref).abs().max())
    print(json.dumps(dict(model=MODEL,revision=REVISION if not args.local else None,parameters=params,threads=args.threads,partial_quantization=True,layers=records,fp32=base,packed=packed,decode_speedup=base['median_decode_ms']/packed['median_decode_ms'],shared_process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':main()
