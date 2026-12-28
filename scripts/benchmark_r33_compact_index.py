"""Exact full-memory count equivalence, compact native index and same PPL."""
from pathlib import Path
import argparse,hashlib,json,time,random,statistics
import numpy as np
from axiom_gtc.conditional_information_memory_r33 import *
from benchmark_r4_hybrid_lifetime import data,blocks
ROOT=Path(__file__).resolve().parents[1]
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);q.add_argument('--memory-receipt',type=Path,required=True);a=q.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    lib=ROOT/'native/continuum_phase/bin/linux-x86_64/libcontext_automaton_r33.so';parts,_=data();vt,vy,vm=blocks(parts[1]);tt,ty,tm=blocks(parts[2])
    t=time.perf_counter();tables=build_counts(parts[0],12);setup=time.perf_counter()-t;fullbytes=sum(v.nbytes for v in tables);cv=context_counts(tables,vt);ct=context_counts(tables,tt)
    mem=json.loads(a.memory_receipt.read_text())['selected_memory'];params=next(r for r in mem if r['mode']=='all');oldp=hierarchical(ct[tm.ravel()],params['params'],params['style'])
    t=time.perf_counter();source=ReverseFMContext.build(parts[0],128);source_setup=time.perf_counter()-t
    candidates={}
    for b in (64,128,256):candidates[f'byte-{b}']=ReverseFMContext.build(parts[0],b)
    for b in (128,256,512,1024):candidates[f'bitplane-{b}']=BitplaneFMContext.from_reverse(source,b)
    auto,ainfo=build_automaton(parts[0],12,bounded=False);packed=CompactContextAutomaton.from_automaton(auto);candidates['weighted-automaton']=packed
    def get(name,index,tokens):return index.context_counts(tokens,lib) if name=='weighted-automaton' else index.context_counts(tokens,12,lib)
    rows=[];rng=random.Random(92173);times={k:[] for k in ['explicit']+list(candidates)};diffs={}
    for name,index in candidates.items():
        v=get(name,index,vt);p=get(name,index,tt);assert np.array_equal(v,cv) and np.array_equal(p,ct)
        pr=hierarchical(p[tm.ravel()],params['params'],params['style']);assert np.array_equal(pr,oldp)
        diffs[name]={'validation_count_mismatches':0,'test_count_mismatches':0,'next_token_probability_mismatches':0}
    for _ in range(11):
        names=list(times);rng.shuffle(names)
        for k in names:
            t=time.perf_counter();out=context_counts(tables,tt) if k=='explicit' else get(k,candidates[k],tt).astype(float);times[k].append(time.perf_counter()-t)
    m_old=statistics.median(times['explicit'])
    # The compact bit-plane 256 version is balanced speed/storage; 1024
    # minimizes memory. Validate all contexts *in the training table* too.
    all_rows=sum(len(v.keys) for v in tables);checks=[]
    for name in ('bitplane-256','bitplane-1024'):
        index=candidates[name];count=0
        for k,t in enumerate(tables):
            p=bitplane_query_keys(index,t.keys,k,lib);ref=t.dense(t.keys);assert np.array_equal(p,ref);count+=len(t.keys)
        assert count==all_rows;checks.append({'index':name,'all_observed_training_context_rows':count,'exact_count_mismatches':0})
        index.save(a.out/f'{name}.npz')
    # Also preserve faster byte-64 as optional speed arm.
    candidates['byte-64'].save(a.out/'byte-64.npz')
    for name,index in candidates.items():
        med=statistics.median(times[name]);row=dict(index=name,bytes=index.nbytes,compression_ratio=fullbytes/index.nbytes,reduction=1-index.nbytes/fullbytes,median_query_seconds=med,lookup_speedup=m_old/med,**diffs[name]);rows.append(row);print(name,row['bytes'],round(row['reduction'],5),round(row['lookup_speedup'],4),flush=True)
    # PPL stays identical for every model-memory mixture if p_memory is identical.
    a.out.joinpath('receipt.json').write_text(json.dumps({'scope':'exact full-memory counts from original training corpus; full observed training context rows plus complete validation/test, identical smoothed memory probabilities; same float64 output in timing; not a new quality or hardware claim','original_table_bytes':fullbytes,'original_build_seconds':setup,'original_median_query_seconds':m_old,'fm_construction_seconds':source_setup,'all_training_rows':checks,'weighted_automaton':ainfo,'candidates':rows,'timings':times,'stored_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.out.glob('*.npz')}},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
