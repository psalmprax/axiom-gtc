"""Adapt a real pretrained Pythia MLP projection under held-out corpus gates.

Frozen pretrained backbone; train factors of selected MLP projections
across a bounded suffix of transformer blocks. This is partial parameter-efficient adaptation, not full
pretrained training. All candidate selection uses validation, never test.
"""
import argparse,copy,hashlib,json,math,statistics,time
import torch
from axiom_gtc.latent_transformer import LowRankLinear
from axiom_gtc.factor_initialization import candidate_ranks,factor_basis,factor_from_basis,covariance_basis,sampled_covariance_basis
from adaptive_real_training import compress_factor
from standard_corpus import DATASET,REV
from pretrained_mixed import MODELS
def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import snapshot_download,hf_hub_download
    from axiom_gtc.download_retry import retry_download
    from pathlib import Path
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=64);p.add_argument('--threads',type=int,default=2);p.add_argument('--layers',type=int,default=1);p.add_argument('--projections',choices=('input','both','all'),default='input');a=p.parse_args()
    if not 32<=a.steps<=256 or not 1<=a.threads<=8 or not 1<=a.layers<=6 or a.layers*({'input':1,'both':2,'all':4}[a.projections])>24:raise ValueError('training budget')
    torch.set_num_threads(a.threads);torch.set_float32_matmul_precision('highest');torch.manual_seed(2026)
    name,revision=MODELS['pythia'];root=retry_download(snapshot_download,name,revision=revision,allow_patterns=['*.json','*.safetensors','*.txt'])
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval().requires_grad_(False)
    data={};digests={}
    for split in ('train','validation','test'):
        path=Path(retry_download(hf_hub_download,DATASET,f'wikitext-2-raw-v1/{split}-00000-of-00001.parquet',repo_type='dataset',revision=REV))
        text='\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())[:150000]
        ids=tok(text,return_tensors='pt',add_special_tokens=False,verbose=False).input_ids[0];data[split]=ids
        digests[split]=dict(file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),token_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),tokens=ids.numel())
    seq=32;g=torch.Generator().manual_seed(2026)
    starts=torch.randint(0,len(data['train'])-seq,(a.steps,2),generator=g)
    # Search and final audit share no input/target positions. Neither
    # audit nor test participates in rank search or optimizer updates.
    blocks=torch.randperm(len(data['validation'])//(seq+1),generator=g)
    if len(blocks)<64:raise ValueError('validation coverage')
    ev=blocks[:32]*(seq+1);audit=blocks[32:64]*(seq+1)
    digests['validation']['search_starts_sha256']=hashlib.sha256(ev.numpy().tobytes()).hexdigest()
    digests['validation']['audit_starts_sha256']=hashlib.sha256(audit.numpy().tobytes()).hexdigest()
    tv=torch.randperm((len(data['test'])-1)//seq,generator=g)[:64]*seq
    def batch(split,ids):return data[split][ids[:,None]+torch.arange(seq+1)]
    def score(split,idx):
        loss=0.;correct=total=0
        with torch.no_grad():
            for ids in idx.split(4):
                x=batch(split,ids);z=m(x[:,:-1],use_cache=False).logits;y=x[:,1:];total+=y.numel()
                loss+=float(torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),y.reshape(-1),reduction='sum'))
                correct+=int((z.argmax(-1)==y).sum())
        if not total or not math.isfinite(loss):raise ValueError('nonfinite or empty evaluation')
        return dict(nll=loss/total,accuracy=correct/total,targets=total)
    if a.layers>len(m.gpt_neox.layers):raise ValueError('layer budget')
    targets=[]
    for i in range(len(m.gpt_neox.layers)-a.layers,len(m.gpt_neox.layers)):
        block=m.gpt_neox.layers[i]
        for key in ('dense_h_to_4h','dense_4h_to_h') if a.projections in ('both','all') else ('dense_h_to_4h',):
            targets.append((f'{i}.mlp.{key}',block.mlp,key,getattr(block.mlp,key)))
        if a.projections=='all':
            for key in ('query_key_value','dense'):
                targets.append((f'{i}.attention.{key}',block.attention,key,getattr(block.attention,key)))
    dense=score('test',tv);dense_val=[score('validation',r) for r in ev.split(16)]
    dense_audit=[score('validation',r) for r in audit.split(16)]
    original_bytes=sum(o.weight.numel()*4 for _,_,_,o in targets)
    dense_model_bytes=sum(p.numel()*p.element_size() for p in m.parameters())
    def install(modules):
        if len(modules)!=len(targets):raise ValueError('projection count')
        for z,(_,parent,key,_) in zip(modules,targets):setattr(parent,key,z)
    # Training-only calibration, disjoint from validation and test.
    # Record feature RMS, not full activation tensors.
    stats=[torch.zeros(o.in_features,dtype=torch.float64) for _,_,_,o in targets];counts=[0]*len(targets);hooks=[]
    samples=[[] for _ in targets]
    grams=[torch.zeros((o.in_features,o.in_features),dtype=torch.float64) if o.in_features<=512 else None for _,_,_,o in targets]
    def hook(j):
        def collect(_mod,args):
            z=args[0].detach().reshape(-1,args[0].shape[-1]).double()
            stats[j].add_(z.square().sum(0));counts[j]+=len(z)
            if grams[j] is None and counts[j]<=256:samples[j].append(z.float())
            if grams[j] is not None:grams[j].add_(z.T@z)
        return collect
    for j,(_,_,_,o) in enumerate(targets):hooks.append(o.register_forward_pre_hook(hook(j)))
    try:
        with torch.no_grad():
            for ix in starts[:4]:m(batch('train',ix)[:,:-1],use_cache=False)
    finally:
        for h in hooks:h.remove()
    rms=[(s/c).sqrt().float() for s,c in zip(stats,counts)]
    first=[o for _,_,_,o in targets];initial=[];init_start=time.perf_counter_ns()
    for j,(_,_,_,o) in enumerate(targets):
        ranks=candidate_ranks(o.in_features,o.out_features);best_rank=min(o.in_features,o.out_features)+1
        for method in ('activation_rms','covariance','unweighted') if grams[j] is not None else ('activation_rms','sampled_covariance','unweighted'):
            basis=covariance_basis(o.weight.detach(),grams[j]/counts[j]) if method=='covariance' else sampled_covariance_basis(o.weight.detach(),torch.cat(samples[j])) if method=='sampled_covariance' else factor_basis(o.weight.detach(),rms[j] if method=='activation_rms' else None)
            for k in sorted(ranks):
                if k>=best_rank:continue
                z=factor_from_basis(o,k,basis);trial=first.copy();trial[j]=z;install(trial)
                vals=[score('validation',r) for r in ev.split(16)]
                delta=[v['nll']-b['nll'] for v,b in zip(vals,dense_val)]
                ok=max(delta)<=.02
                initial.append(dict(projection=targets[j][0],rank=k,method=method,dense_validation_delta=delta,admitted=ok,weight_fraction=k*(o.in_features+o.out_features)/o.weight.numel()))
                if ok:first=trial;best_rank=k;break
            install(first)
            if ranks and best_rank==min(ranks):break
        del basis
    init_ns=time.perf_counter_ns()-init_start
    active=tuple(j for j,z in enumerate(first) if isinstance(z,LowRankLinear))
    first=tuple(first)
    if not active:
        print(json.dumps(dict(kind='pretrained_factor_adaptation_rejected',model=name,revision=revision,reason='no initial factor candidate met dense validation gate',initial_candidates=initial,initial_search_ns=init_ns,digests=digests)),flush=True);return
    def train(modules,rows):
        install(modules);params=[p for z in modules for p in z.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=2e-4);lat=[]
        for ids in rows:
            x=batch('train',ids);t=time.perf_counter_ns()
            z=m(x[:,:-1],use_cache=False).logits
            loss=torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),x[:,1:].reshape(-1))
            if not torch.isfinite(loss).item():raise ValueError('nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
            lat.append(time.perf_counter_ns()-t)
        return sum(lat),statistics.median(lat[2:])
    cut=a.steps//2;t0,med0=train(first,starts[:cut])
    reference=[score('validation',r) for r in ev.split(16)]
    # Greedy coordinate search. The gate is relative to the common fixed
    # reference AND original dense backbone, never a drifting local baseline.
    selected=list(copy.deepcopy(first));candidates=[];t=time.perf_counter_ns()
    for j in active:
        k0=first[j].down.out_features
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
        audit_values=[score('validation',r) for r in audit.split(16)]
        audit_delta=[r['nll']-b['nll'] for r,b in zip(audit_values,dense_audit)]
        admitted=max(dense_delta)<=.02 and max(audit_delta)<=.02
        model_bytes=sum(p.numel()*p.element_size() for p in m.parameters())
        result=score('test',tv)
        # Rejected candidates never become the selected model; the original
        # dense projections remain available for complete rollback.
        if not admitted:install(tuple(o for _,_,_,o in targets))
        print(json.dumps(dict(kind='pretrained_factor_adaptation',model=name,revision=revision,dataset=DATASET,dataset_revision=REV,digests=digests,route=route,projections=[q[0] for q in targets],ranks=[q.down.out_features if isinstance(q,LowRankLinear) else None for q in z],trainable_parameters=sum(p.numel() for q in z for p in q.parameters() if p.requires_grad),projection_weight_bytes=sum((q.down.weight.numel()+q.up.weight.numel() if isinstance(q,LowRankLinear) else q.weight.numel())*4 for q in z),dense_projection_weight_bytes=original_bytes,training_tokens=a.steps*2*seq,median_first_step_ns=med0,median_second_step_ns=med,training_ns=t0+total,search_ns=search if route=='adaptive' else 0,dense_test=dense,test=result,initial_candidates=initial,initial_search_ns=init_ns,rank_candidates=candidates,dense_validation_delta=dense_delta,independent_audit_delta=audit_delta,independent_audit_targets=sum(r['targets'] for r in audit_values),model_parameter_bytes=model_bytes,dense_model_parameter_bytes=dense_model_bytes,validation_admitted=admitted,selected_route=route if admitted else 'original_dense',optimizer_reset_both_arms=True)),flush=True)
if __name__=='__main__':main()
