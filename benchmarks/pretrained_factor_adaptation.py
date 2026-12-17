"""Adapt a real pretrained Pythia MLP projection under held-out corpus gates.

Frozen pretrained backbone; train factors of selected MLP projections
across a bounded suffix of transformer blocks. This is partial parameter-efficient adaptation, not full
pretrained training. All candidate selection uses validation, never test.
"""
import argparse,copy,hashlib,json,math,statistics,time
import torch
from axiom_gtc.latent_transformer import LowRankLinear
from adaptive_real_training import compress_factor
from standard_corpus import DATASET,REV
from pretrained_mixed import MODELS
def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download,hf_hub_download
    from pathlib import Path
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=64);p.add_argument('--threads',type=int,default=2);p.add_argument('--layers',type=int,default=1);p.add_argument('--projections',choices=('input','both'),default='input');a=p.parse_args()
    if not 32<=a.steps<=256 or not 1<=a.threads<=8 or not 1<=a.layers<=6 or a.layers*(2 if a.projections=='both' else 1)>6:raise ValueError('training budget')
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision('highest');torch.manual_seed(2026)
    name,revision=MODELS['pythia'];root=snapshot_download(name,revision=revision,allow_patterns=['*.json','*.safetensors','*.txt'])
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    data={};digests={}
    for split in ('train','validation','test'):
        path=Path(hf_hub_download(DATASET,f'wikitext-2-raw-v1/{split}-00000-of-00001.parquet',repo_type='dataset',revision=REV))
        text='\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())[:150000]
        ids=tok(text,return_tensors='pt',add_special_tokens=False,verbose=False).input_ids[0];data[split]=ids
        digests[split]=dict(file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),token_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),tokens=ids.numel())
    seq=32;g=torch.Generator().manual_seed(2026)
    starts=torch.randint(0,len(data['train'])-seq,(a.steps,2),generator=g)
    ev=torch.randperm((len(data['validation'])-1)//seq,generator=g)[:32]*seq
    tv=torch.randperm((len(data['test'])-1)//seq,generator=g)[:64]*seq
    def batch(split,ids):return data[split][ids[:,None]+torch.arange(seq+1)]
    def score(split,idx):
        loss=0.;correct=total=0
        with torch.no_grad():
            for ids in idx.split(4):
                x=batch(split,ids);z=m(x[:,:-1],use_cache=False).logits;y=x[:,1:];total+=y.numel()
                loss+=float(torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),y.reshape(-1),reduction='sum'))
                correct+=int((z.argmax(-1)==y).sum())
        return dict(nll=loss/total,accuracy=correct/total,targets=total)
    if a.layers>len(m.gpt_neox.layers):raise ValueError('layer budget')
    targets=[]
    for i in range(len(m.gpt_neox.layers)-a.layers,len(m.gpt_neox.layers)):
        parent=m.gpt_neox.layers[i].mlp
        for key in ('dense_h_to_4h','dense_4h_to_h') if a.projections=='both' else ('dense_h_to_4h',):
            targets.append((f'{i}.{key}',parent,key,getattr(parent,key)))
    dense=score('test',tv);dense_val=[score('validation',r) for r in ev.split(16)]
    original_bytes=sum(o.weight.numel()*4 for _,_,_,o in targets)
    def install(modules):
        if len(modules)!=len(targets):raise ValueError('projection count')
        for z,(_,parent,key,_) in zip(modules,targets):setattr(parent,key,z)
    def factorize(orig,rank):
        u,s,v=torch.linalg.svd(orig.weight.detach(),full_matrices=False)
        z=LowRankLinear(orig.in_features,orig.out_features,rank,bias=orig.bias is not None)
        with torch.no_grad():
            z.up.weight.copy_(u[:,:rank]*s[:rank].sqrt());z.down.weight.copy_(s[:rank,None].sqrt()*v[:rank])
            if orig.bias is not None:z.up.bias.copy_(orig.bias)
        if z.up.bias is not None:z.up.bias.requires_grad_(False)
        return z
    ranks=tuple(min(128,o.in_features,o.out_features) for _,_,_,o in targets)
    first=tuple(factorize(o,k) for k,(_,_,_,o) in zip(ranks,targets))
    def train(modules,rows):
        install(modules);params=[p for z in modules for p in z.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=2e-4);lat=[]
        for ids in rows:
            x=batch('train',ids);t=time.perf_counter_ns()
            z=m(x[:,:-1],use_cache=False).logits
            loss=torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),x[:,1:].reshape(-1))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
            lat.append(time.perf_counter_ns()-t)
        return sum(lat),statistics.median(lat[2:])
    cut=a.steps//2;t0,med0=train(first,starts[:cut])
    reference=[score('validation',r) for r in ev.split(16)]
    # Greedy coordinate search. The gate is relative to the common fixed
    # reference AND original dense backbone, never a drifting local baseline.
    selected=list(copy.deepcopy(first));candidates=[];t=time.perf_counter_ns()
    for j,k0 in enumerate(ranks):
        for k in sorted(set(max(1,k0*i//4) for i in (1,2,3))):
            if k>=k0:continue
            z=compress_factor(first[j],k)
            if z.up.bias is not None:z.up.bias.requires_grad_(False)
            trial=selected.copy();trial[j]=z;install(trial)
            values=[score('validation',r) for r in ev.split(16)]
            delta=[r['nll']-b['nll'] for r,b in zip(values,reference)]
            dense_delta=[r['nll']-b['nll'] for r,b in zip(values,dense_val)]
            ok=max(delta)<=.02 and max(dense_delta)<=.02
            candidates.append(dict(projection=targets[j][0],rank=k,validation_delta=delta,dense_validation_delta=dense_delta,admitted=ok))
            if ok:selected=trial;break
        install(selected)
    search=time.perf_counter_ns()-t
    fixed=copy.deepcopy(first)
    for route,z in (('fixed',fixed),('adaptive',tuple(selected))):
        total,med=train(z,starts[cut:])
        valid=[score('validation',r) for r in ev.split(16)];dense_delta=[r['nll']-b['nll'] for r,b in zip(valid,dense_val)]
        result=score('test',tv)
        print(json.dumps(dict(kind='pretrained_factor_adaptation',model=name,revision=revision,dataset=DATASET,dataset_revision=REV,digests=digests,route=route,projections=[q[0] for q in targets],ranks=[q.down.out_features for q in z],trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),projection_weight_bytes=sum((q.down.weight.numel()+q.up.weight.numel())*4 for q in z),dense_projection_weight_bytes=original_bytes,training_tokens=a.steps*2*seq,median_first_step_ns=med0,median_second_step_ns=med,training_ns=t0+total,search_ns=search if route=='adaptive' else 0,dense_test=dense,test=result,rank_candidates=candidates,dense_validation_delta=dense_delta,validation_admitted=max(dense_delta)<=.02,optimizer_reset_both_arms=True)),flush=True)
if __name__=='__main__':main()
