"""Train-only geometry discovery and adaptive causal quantum STEM plan tuning."""
import argparse,hashlib,json,random,resource,statistics,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import stem_advanced_curriculum as c
import stem_advanced_canonical as canonical
from axiom_gtc.geometric_transformer_compression import collect_covariances,allocate,apply_plan
from axiom_gtc.geometric_attention_padding import enable_padded_geometry
from axiom_gtc.stem_geometric_adaptive import load_plan_model,AdaptiveCausalQuantumFFN,canonicalize_prompt

ROOT=Path(__file__).resolve().parents[1]
SEED=261247
B=24
STEPS=228
SAVINGS=.30
NOVELTY_QUANTILE=.70

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def datahash(rows):return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
def source_checkpoint(mode,seed):
    return ROOT/'benchmarks/data/stem-advanced-canonical-checkpoints'/f'stem-advanced-{mode}-{seed}.npz'

def original_config(mode):return {'mode':mode,'vocabulary':c.TOKENS,'plan':None,'threshold':None,'padded':True,'force_every':3}

def fresh_rows(parts,seed=261299):
    """Independent disjoint binding and keyword permutations; no new family."""
    rng=random.Random(seed);seen={task:set() for task in c.TASKS}
    for rows in parts.values():
        for _,_,task,bind in rows:seen[task].add(tuple(bind[r] for r in c.TASKS[task]['roles']))
    result=[]
    for task,v in c.TASKS.items():
        for _ in range(12):
            bind=c.mapping(rng,v['roles'],seen[task]);pairs=list(bind.items());rng.shuffle(pairs)
            words=list(v['words']);rng.shuffle(words)
            p=['task',v['domain']]+words+['given']+[t for role,slot in pairs for t in (slot,role)]+['solve']
            result.append((canonicalize_prompt(p),v['plan']+['EOS'],task,bind))
    assert len({tuple(row[0]) for row in result})==len(result)
    return result

def batches(parts,seed,steps):
    x,y=c.tensors(parts['train']);rng=torch.Generator().manual_seed(seed+500);groups=[]
    while len(groups)<steps:groups.extend(torch.randperm(len(x),generator=rng).split(B))
    return x,y,groups[:steps]

def tune(model,parts,seed,steps=STEPS,lr=.001):
    x,y,groups=batches(parts,seed,steps)
    opt=torch.optim.AdamW(model.parameters(),lr=lr);elapsed=0.;best=c.val_nll(model,parts['validation']);beststep=0;history=[{'step':0,'validation_nll':best,'seconds':0.}]
    state={k:v.detach().clone() for k,v in model.state_dict().items()};sha=hashlib.sha256()
    for step,ids in enumerate(groups,1):
        sha.update(ids.numpy().tobytes());model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        z=model(x[ids]);loss=F.cross_entropy(z.reshape(-1,len(c.TOKENS)),y[ids].flatten(),ignore_index=-100);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();elapsed+=time.perf_counter()-t
        if step%38==0 or step==steps:
            nll=c.val_nll(model,parts['validation']);history.append({'step':step,'validation_nll':nll,'seconds':elapsed})
            if nll<best:best=nll;beststep=step;state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);model.eval()
    return {'steps':steps,'training_seconds':elapsed,'best_step':beststep,'validation_nll':best,'history':history,'batch_sha256':sha.hexdigest()}

def calibrate(model,parts):
    x,_=c.tensors(parts['train']);g=torch.Generator().manual_seed(261311)
    ids=torch.randperm(len(x),generator=g)[:192]
    covs,counts=collect_covariances(model,[x[i] for i in ids.split(B)])
    return covs,counts,ids.tolist()

def threshold_calibration(model,parts,ids):
    raw=[];x,_=c.tensors(parts['train'])
    def hook(module,args,out):raw.append(out.detach()[:,::4,:])
    handle=model.block2.ffn.input.register_forward_hook(hook);model.eval()
    try:
        with torch.no_grad():
            for i in torch.tensor(ids).split(B):model(x[i])
    finally:handle.remove()
    allraw=torch.cat(raw);valid=x[ids][:,::4]!=c.PAD
    values=AdaptiveCausalQuantumFFN.novelty(allraw)[valid[:,1:]]
    return float(torch.quantile(values,NOVELTY_QUANTILE)),len(values)

def model_config(mode,plan=None,threshold=None):
    conf=original_config(mode);conf.update({'plan':plan,'threshold':threshold});return conf

def evaluate(model,rows,seed):
    """Measured teacher NLL and real greedy execution against independent formula."""
    counts={'circuit_rows':0,'circuit_calls':0}
    model.eval()
    def hook(module,args):counts['circuit_rows']+=int(args[0].shape[0]);counts['circuit_calls']+=1
    handle=model.block2.ffn.circuit.register_forward_pre_hook(hook) if model.mode=='hybrid' else None
    try:
        t=time.perf_counter();nll=c.val_nll(model,rows);teacher=time.perf_counter()-t
        teacher_counts=counts.copy();counts.update(circuit_rows=0,circuit_calls=0)
        t=time.perf_counter();preds=c.predict(model,rows);greedy=time.perf_counter()-t
        greedy_counts=counts.copy()
    finally:
        if handle is not None:handle.remove()
    rng=random.Random(seed);exact=executed=individual=0;domains={};digest_out=hashlib.sha256();samples={}
    t=time.perf_counter()
    for (prompt,answer,task,binding),p in zip(rows,preds):
        digest_out.update(json.dumps(p).encode());exact+=p==answer
        values=[c.values(task,rng,large=True) for _ in range(3)]
        actual=[c.execute(p,c.bind_values(prompt,{binding[k]:value for k,value in v.items()})) for v in values]
        expected=[c.reference(task,v) for v in values]
        hit=actual==expected;executed+=hit;individual+=sum(a==b for a,b in zip(actual,expected))
        domain=c.TASKS[task]['domain'];d=domains.setdefault(domain,[0,0]);d[0]+=int(hit);d[1]+=1
        if hit and task not in samples:samples[task]={'prompt':prompt,'plan':p,'roles':values[0],'expected':str(expected[0])}
    return {'nll':nll,'examples':len(rows),'plan_exact':exact,'three_assignments_exact':executed,'individual_exact':individual,'individual_total':3*len(rows),
            'domain_exact':domains,'prediction_sha256':digest_out.hexdigest(),'teacher_seconds':teacher,'generation_seconds':greedy,'execution_seconds':time.perf_counter()-t,
            'teacher_circuit':teacher_counts,'generation_circuit':greedy_counts,'successful_samples':samples}

def param_ledger(model):
    return {'parameters':sum(p.numel() for p in model.parameters()),'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters())}

def save(model,config,folder,name):
    folder.mkdir(parents=True,exist_ok=True);p=folder/(name+'.npz');conf=folder/(name+'.json')
    np.savez_compressed(p,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()});conf.write_text(json.dumps(config,indent=2)+'\n')
    return {'checkpoint':str(p.relative_to(ROOT)),'checkpoint_sha256':digest(p),'checkpoint_bytes':p.stat().st_size,
            'config':str(conf.relative_to(ROOT)),'config_sha256':digest(conf)}

def run(out,folder,seed):
    parts=canonical.parts();fresh=fresh_rows(parts)
    parts_hash=datahash(parts);original=json.loads((ROOT/'benchmarks/stem-advanced-canonical-receipt.json').read_text())
    assert parts_hash==original['data_sha256']
    result={'base':'164393113f130fb025f8f2312e7a29b3500d630f','seed':seed,'source_checkpoint_sha256':{},'data_sha256':parts_hash,'fresh_data_sha256':datahash(fresh),
            'sizes':{**{k:len(v) for k,v in parts.items()},'fresh':len(fresh)},'requested_rank_savings':SAVINGS,'novelty_train_quantile':NOVELTY_QUANTILE,'matched_updates':STEPS,
            'scope':'Known 30 synthetic task families across 12 domains; unordered keyword canonicalization only. Equal continued updates/optimizer/batch schedule, train-only calibration, validation-only checkpoint selection, original and fresh disjoint bindings, numeric exact execution. No new task-family or physical quantum claim.',
            'arms':{}}
    def record(name,m,conf,training,save_model=True,extra=None):
        arm={**param_ledger(m),'training':training,'config_inline':conf}
        if save_model:arm.update(save(m,conf,folder,name))
        else:
            p=source_checkpoint(conf['mode'],seed);arm.update(checkpoint=str(p.relative_to(ROOT)),checkpoint_sha256=digest(p),checkpoint_bytes=p.stat().st_size)
        arm['test']=evaluate(m,parts['test'],261248);arm['fresh']=evaluate(m,fresh,261367)
        if extra:arm.update(extra)
        result['arms'][name]=arm
        print(name,arm['parameters'],arm['test']['nll'],arm['test']['three_assignments_exact'],arm['fresh']['nll'],arm['fresh']['three_assignments_exact'],arm['test']['generation_circuit']['circuit_rows'],flush=True)
        out.write_text(json.dumps(result,indent=2)+'\n')
    for mode in ('classical','hybrid'):
        ck=source_checkpoint(mode,seed);result['source_checkpoint_sha256'][mode]=digest(ck)
        m=load_plan_model(ck,original_config(mode))
        record('frozen_'+mode,m,original_config(mode),{'steps':0,'validation_nll':c.val_nll(m,parts['validation'])},False)
        m=load_plan_model(ck,original_config(mode));record('dense_continued_'+mode,m,original_config(mode),tune(m,parts,seed))
        m=load_plan_model(ck,original_config(mode));covs,counts,ids=calibrate(m,parts);plan=allocate(m,'geometry',SAVINGS,covs);apply_plan(m,plan,covs);enable_padded_geometry(m)
        if mode=='classical':
            record('geometry_classical',m,model_config(mode,plan),tune(m,parts,seed),extra={'calibration_counts':counts})
        else:
            # One shared factor initialization BEFORE either arm's fine-tuning.
            threshold,n=threshold_calibration(m,parts,ids)
            init={k:v.detach().clone() for k,v in m.state_dict().items()}
            record('geometry_fixed_hybrid',m,model_config(mode,plan),tune(m,parts,seed),extra={'calibration_counts':counts})
            from axiom_gtc.stem_geometric_adaptive import build_plan_model
            adaptive=build_plan_model(len(c.TOKENS),mode,plan,threshold,pad_index=c.PAD)
            adaptive.load_state_dict(init)
            record('geometry_adaptive_hybrid',adaptive,model_config(mode,plan,threshold),tune(adaptive,parts,seed),extra={'calibration_counts':counts,'novelty_calibration_count':n})
    hashes={v['training']['batch_sha256'] for v in result['arms'].values() if v['training']['steps']}
    assert len(hashes)==1
    result['matched_batch_sha256']=hashes.pop()
    result['source_sha256']={f:digest(ROOT/f) for f in ('src/axiom_gtc/stem_geometric_adaptive.py','src/axiom_gtc/geometric_transformer_compression.py','benchmarks/stem_geometric_adaptive.py','benchmarks/stem_advanced_curriculum.py','benchmarks/stem_advanced_canonical.py')}
    out.write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint-dir',type=Path,required=True);p.add_argument('--seed',type=int,default=SEED);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    run(a.out,a.checkpoint_dir.resolve(),a.seed)
