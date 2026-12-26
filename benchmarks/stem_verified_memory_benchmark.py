"""Frozen training-only memory; fresh alpha-disjoint constructive and refutation panels."""
import argparse,functools,hashlib,itertools,json,random,tempfile,time,statistics
from pathlib import Path
import numpy as np
import torch
import stem_verified_memory as m
import stem_theorem_search as t
import stem_cost_ranker as c
import stem_native_ranker as n
import stem_native_ranker_fresh as f
import stem_theorem_profiles as old
ROOT=Path(__file__).resolve().parents[1]
SEED=261274

def new_panels(parts,mem):
    prior=[]
    for i,seed in enumerate((261264,261266,261268,261270,261272)):
        prior+=c.fresh(parts,seed,prior,i>=2)
    known={c.canonical_state((),g) for g in prior+[v[0] for k in ('train','validation','test') for v in parts[k]]+parts['negative']}
    roots=mem.root_keys();seen=set(known);rng=random.Random(SEED);panels={}
    def atom(d):
        if d==0 or rng.random()<.66:return rng.choice(t.ATOMS)
        return rng.choice((t.I,t.A,t.O))(atom(d-1),atom(d-1))
    def gen(mode):
        a,b,d,e=(atom(1) for _ in range(4))
        if mode=='fresh':return rng.choice(c.FRESH)(a,b,d,e)
        if mode=='composition':
            # Different composition families: reusable hypotheses and nested
            # branches, not mere alpha-renamed whole training propositions.
            return rng.choice((lambda:t.I(t.A(t.I(a,b),t.I(b,d)),t.I(t.A(a,e),t.A(d,e))),
                lambda:t.I(t.A(t.I(a,b),t.I(d,e)),t.I(t.O(a,d),t.O(b,e))),
                lambda:t.I(t.I(a,b),t.I(t.A(a,d),t.A(t.O(b,e),t.O(d,e)))),
                lambda:t.I(t.A(t.I(a,d),t.I(b,d)),t.I(t.O(a,b),t.A(d,t.O(d,e)))),
                lambda:t.I(t.I(t.A(a,b),d),t.I(t.A(b,a),t.A(d,t.O(d,e))))))()
        return atom(3)
    for mode,num in [('fresh',120),('composition',120),('negative',48)]:
        rows=[]
        for _ in range(30000):
            g=gen(mode);sig=c.canonical_state((),g)
            if sig in seen or m.canonical((),g)[0] in roots or len(t.formula_tokens(g))>60:continue
            ce=m.find_counterexample(g)
            if mode=='negative':
                if ce is None:continue
            elif ce is not None or c.rollout((),g,2048,old.heuristic)[0] is None:continue
            seen.add(sig);rows.append(g)
            if len(rows)==num:break
        assert len(rows)==num,(mode,len(rows));panels[mode]=rows
    # Classical valid but constructive-invalid controls: bounded double-negation elimination/Peirce.
    # These are separately documented controls, not asserted fresh alpha-disjoint positive test rows.
    panels['classical_only']=[t.I(t.I(t.I(a,t.FALSE),t.FALSE),a) for a in ('P','Q')]+[t.I(t.I(t.I(a,b),a),a) for a,b in (('P','Q'),('R','S'))]
    return panels,len(known)

def run(memory_out=None):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parts=t.dataset();mem=m.VerifiedMemory();start=time.perf_counter()
    for goal,_,proof,_ in parts['train']:mem.admit(goal,proof)
    # Training counterexamples are disjoint synthetic atom formulas, never heldout.
    for goal in [t.I('P','Q'),t.A('P','Q'),t.I(t.O('P','Q'),'P')]:mem.admit_counterexample(goal,m.find_counterexample(goal))
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'memory.json';mem.save(p);size=p.stat().st_size;sha=hashlib.sha256(p.read_bytes()).hexdigest();mem=m.VerifiedMemory.load(p)
    build=time.perf_counter()-start
    if memory_out is not None:
        mem.save(memory_out)
        assert hashlib.sha256(Path(memory_out).read_bytes()).hexdigest()==sha
    start=time.perf_counter();index_entries=mem.prepare();index_seconds=time.perf_counter()-start;panels,known=new_panels(parts,mem)
    models={};checkpoints={}
    for mode in ('classical','hybrid'):
        p=ROOT/f'benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{mode}-261264.npz';checkpoints[mode]=hashlib.sha256(p.read_bytes()).hexdigest()
        with np.load(p) as w:
            model=c.Model(mode,w['body.0.weight'].shape[1]);model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
        models[mode]=n.NativeRanker(model,mode)
    result={mode:{k:[] for k in panels} for mode in ('symbolic_fixed','symbolic_closure','symbolic_fixed_memory','symbolic_closure_memory','classical','hybrid','classical_recurrent','hybrid_recurrent','classical_memory','hybrid_memory')}
    copies={k:getattr(c,k) for k in ('closure','size','depth','atoms','facts')}
    for rep in range(3):
        keys=list(result);keys=keys[rep:]+keys[:rep]
        if rep%2:keys.reverse()
        for key in keys:
            for k,v in copies.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
            m.canonical.cache_clear();m.shape.cache_clear()
            if key.startswith('symbolic_fixed'):rank=old.heuristic;stats={}
            elif key.startswith('symbolic_closure'):rank=c.heuristic;stats={}
            else:rank,stats=f.lazy_rank(models[key.split('_')[0]])
            for name,rows in panels.items():
                start=time.perf_counter();counts={'proved':0,'refuted':0,'abstain':0,'nodes':0,'memory_hits':0,'local_hits':0,'memory_hit_cases':0}
                for g in rows:
                    r=m.solve(g,rank,mem if key.endswith('_memory') else None,cap=128,recurrent=('_recurrent' in key or '_memory' in key))
                    for v in ('nodes','memory_hits','local_hits'):counts[v]+=r[v]
                    counts[r['status']]+=1;counts['memory_hit_cases']+=int(r['memory_hits']>0)
                    assert r['status']!='proved' or m.verify((),g,r['proof'])
                    assert r['status']!='refuted' or m.check_counterexample(g,r['counterexample'])
                    if name in ('fresh','composition'):assert r['status']!='refuted'
                    if name=='negative':assert r['status']=='refuted'
                    if name=='classical_only':assert r['status']=='abstain'
                counts['seconds']=time.perf_counter()-start;counts['cases']=len(rows);result[key][name].append(counts)
            print(rep,key,[(k,v[-1]['proved'],v[-1]['nodes'],round(v[-1]['seconds'],4),v[-1]['memory_hits']) for k,v in result[key].items()],flush=True)
    # Bounded node-budget sensitivity on same frozen panels; no result selection.
    budget_results={}
    for cap in (16,32,64,128):
        budget_results[str(cap)]={}
        for mode in ('symbolic_fixed','symbolic_closure','classical','hybrid'):
            for policy in ('direct','memory'):
                for k,v in copies.items():setattr(c,k,functools.lru_cache(maxsize=32768)(v))
                rank=old.heuristic if mode=='symbolic_fixed' else c.heuristic if mode=='symbolic_closure' else f.lazy_rank(models[mode])[0];start=time.perf_counter();proved=nodes=hits=0
                for g in panels['fresh']+panels['composition']:
                    r=m.solve(g,rank,mem if policy=='memory' else None,cap=cap,recurrent=policy=='memory');proved+=r['status']=='proved';nodes+=r['nodes'];hits+=r['memory_hits']
                budget_results[str(cap)][mode+'_'+policy]={'proved':proved,'nodes':nodes,'memory_hits':hits,'seconds':time.perf_counter()-start}
    for k,v in copies.items():setattr(c,k,v)
    summary={k:{p:{'runs':v,'median_seconds':statistics.median(r['seconds'] for r in v)} for p,v in z.items()} for k,z in result.items()}
    return {'scope':'constructive propositional logic, fresh bounded synthetic panels; no general theorem prover, quantum advantage or Lean kernel claim. Matched native ranker checkpoints and 128 expanded-visit cap. Every accepted proof typechecked; all invalid controls independently refuted; classical-only formulas abstained. Three interleaved timing repeats, freeze train-only memory and no test writeback. Symbolic baselines fixed and closure search with explicit typed proof certificates.','source_head':'164393113f130fb025f8f2312e7a29b3500d630f','checkpoint_sha256':checkpoints,'checker_sha256':m.CHECKER_SHA,'seed':SEED,'prior_alpha_classes_excluded':known,'positive_panels_alpha_disjoint':True,'holdout_root_overlap_with_memory':0,'training_roots':len(parts['train']),'training_counterexamples':3,'memory_entries':mem.entries,'memory_serialized_bytes':size,'memory_sha256_file':sha,'memory_build_seconds':build,'index_entries':index_entries,'index_build_seconds':index_seconds,'panel_sha256':{k:m.digest(v) for k,v in panels.items()},'results':summary,'budget_sensitivity_single_run':budget_results}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--memory-out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(run(a.memory_out),indent=2)+'\n')
