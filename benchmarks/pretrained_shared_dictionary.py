"""Pretrained sequential-layer shared dictionary admission on a real model.

Two adjacent attention output projections share one right dictionary;
residual, nonlinear, normalization and attention order is unchanged.
Calibration and admission loss/argmax gates precede a distinct test set.
A rejected compression is a valid result, not a failed benchmark.
"""
import json,math
import torch
from pretrained_mixed import MODELS,TRAIN,ADMISSION,EVAL
class SharedProjection(torch.nn.Module):
    def __init__(self,basis,left,bias):
        super().__init__();self.register_buffer('basis',basis);self.register_buffer('left',left)
        self.register_buffer('bias',None if bias is None else bias.detach().clone())
    def forward(self,x):
        z=(x@self.basis.T)@self.left.T
        return z if self.bias is None else z+self.bias
def metrics(model,seqs,ref=None):
    outputs=[];nll=0.;correct=total=0
    with torch.inference_mode():
        for i,x in enumerate(seqs):
            z=model(input_ids=x,use_cache=False).logits[:,:-1].detach()
            if not torch.isfinite(z).all().item():raise RuntimeError('nonfinite logits')
            nll+=float(torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),x[:,1:].reshape(-1),reduction='sum'))
            total+=x.numel()-1
            if ref is not None:correct+=int((z.argmax(-1)==ref[i].argmax(-1)).sum())
            outputs.append(z)
    return dict(nll=nll/total,top1_agreement=None if ref is None else correct/total,targets=total),outputs
def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download
    name,rev=MODELS['pythia'];root=snapshot_download(name,revision=rev,allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    m=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    sets=[[tok(t,return_tensors='pt',truncation=True,max_length=32).input_ids for t in s] for s in (TRAIN,ADMISSION,EVAL)]
    refs=[metrics(m,s) for s in sets]
    parents=[m.gpt_neox.layers[i].attention for i in (0,1)]
    mods=[a.dense for a in parents];w=[a.weight.detach() for a in mods]
    d=w[0].shape[1]
    if any(t.shape!=(d,d) for t in w) or d>1024:raise ValueError('dictionary shape')
    with torch.no_grad():_,_,v=torch.linalg.svd(torch.cat(w).double(),full_matrices=False)
    dense_bytes=sum(t.numel()*t.element_size() for t in w)
    rows=[];selected=None
    def install(rank):
        basis=v[:rank].float().contiguous()
        for p,a,t in zip(parents,mods,w):p.dense=SharedProjection(basis,(t@basis.T).contiguous(),a.bias).eval()
        return basis
    def restore():
        for p,a in zip(parents,mods):p.dense=a
    try:
        for rank in sorted({max(1,d//16),d//8,d//4,d//2,5*d//8}):
            size=3*rank*d*4
            if size>=dense_bytes:continue
            basis=install(rank);local=[]
            for p,t in zip(parents,w):
                local.append(float((t-p.dense.left@basis).abs().sum(1).max()))
            a,_=metrics(m,sets[0],refs[0][1]);b,_=metrics(m,sets[1],refs[1][1])
            delta=[a['nll']-refs[0][0]['nll'],b['nll']-refs[1][0]['nll']]
            ok=max(delta)<=.02 and min(a['top1_agreement'],b['top1_agreement'])>=.95
            rows.append(dict(rank=rank,logical_bytes=size,induced_linf_residual=local,calibration=a,admission=b,delta_nll=delta,admitted=ok))
            restore()
            if ok:selected=rank;break
        test=None
        if selected is not None:
            install(selected);test,_=metrics(m,sets[2],refs[2][1]);test['delta_nll']=test['nll']-refs[2][0]['nll']
            test['passed']=test['delta_nll']<=.02 and test['top1_agreement']>=.95
        print(json.dumps(dict(kind='pretrained_sequential_dictionary',model=name,revision=rev,selected_rank=selected,heldout=test,original_weight_bytes=dense_bytes,candidates=rows,baseline=[r[0] for r in refs],scope='two real adjacent attention output projections; three disjoint text fixtures')),flush=True)
    finally:restore()
if __name__=='__main__':main()
