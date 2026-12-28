"""Supplementary equal-new-target-exposure comparison, added after primary plan."""
import json,sys
from pathlib import Path
import numpy as np
from lm_count_review import data,blocks,pride,train_counts,count_eval,OUT

def compact_bytes(tables):
    nbytes=[]
    for t in tables:
        live=np.flatnonzero(t.sum(1)); nnz=int(np.count_nonzero(t));nbytes.append({'rows':len(live),'positive_context_target_counts':nnz,'packed_CSR_fields_bytes':len(live)*2+(len(live)+1)*4+nnz*(1+4)})
    return nbytes

def main():
    a,_=data();p,_,_=pride();ad=[blocks(v) for v in a];pd=[blocks(v) for v in p];results={'scope':'Post-primary-plan supplementary count baseline with exactly the same new Pride training block selection as the matched neural families; count table sees each selected block once, no inherited Alice weights; this is exploratory, independently reported. CSR bytes are explicit array format, not process RSS or query time.','alice_packed':compact_bytes(train_counts(ad[0])),'pride_packed':compact_bytes(train_counts(pd[0])),'restricted':[]}
    for seed in [2812,2813]:
        x,y,m=pd[0];rr=np.random.default_rng(seed);idx=rr.permutation(len(x)-1)[:400*16];assert len(set(idx.tolist()))==len(idx);ds=[(x[idx],y[idx],m[idx]),pd[1],pd[2]];r=count_eval(ds);results['restricted'].append({'seed':seed,'unique_blocks':len(idx),'presented_targets':int(m[idx].sum()),'count_baseline':r});print(seed,[(k,v['test']['perplexity']) for k,v in r['models'].items()],flush=True)
    (OUT/'supplementary.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
