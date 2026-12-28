"""Check explicit sparse-array storage, not process RSS or query timing."""
import json,numpy as np
from lm_count_review import data,blocks,pride,train_counts,OUT
out={}
for name,ids in [('alice',data()[0][0]),('pride',pride()[0][0])]:
    ts=train_counts(blocks(ids)); rr=[]
    for t in ts:
        rows=np.flatnonzero(t.sum(1)); i,j=np.nonzero(t);keys=rows.astype(np.uint16);offsets=np.r_[0,np.cumsum(np.count_nonzero(t[rows],axis=1))].astype(np.uint32);symbols=j.astype(np.uint8);counts=t[i,j];u=np.zeros_like(t);u[np.repeat(keys,np.diff(offsets)),symbols]=counts;assert np.array_equal(u,t); rr.append({'rows':len(keys),'entries':len(symbols),'bytes':sum(a.nbytes for a in (keys,offsets,symbols,counts)),'exact_roundtrip':True})
    out[name]={'rows':rr,'total_packed_array_bytes':sum(r['bytes'] for r in rr)}
(OUT/'packed_counts_roundtrip.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
