"""Actual learned cost-model scores replay on selected encoded backend."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from encoded_hybrid_transformer import EncodedCircuit
import stem_cost_ranker as c
import stem_theorem_search as t
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.batched_css_sector import NativeBatchParityDecoder

@torch.no_grad()
def run(path,n):
    torch.set_num_threads(1)
    def load():
        m=c.Model("hybrid",n)
        with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
        return m.eval()
    parts=t.dataset();rows=c.fresh(parts,261266,c.fresh(parts));candidates=[]
    for f in rows[:8]:
        _,trace,_=t.search(f,2048)
        for ctx,g,_ in trace:
            aa=t.actions(ctx,g)
            if len(aa)>1:candidates.extend(c.features(ctx,g,a) for a in aa)
    ids=np.sort(np.random.default_rng(261267).choice(len(candidates),16,replace=False))
    x=torch.tensor([candidates[i] for i in ids],dtype=torch.float32);truth=load()(x)
    code=parity_twelve_css64();xd=NativeFusedPhysicalX7(code,TWELVE_TARGET_MASK);zd=NativePackedZML(code);dec=NativeBatchParityDecoder(xd,zd);panels={}
    try:
        for weight in (1,5):
            m=load();old=m.quantum;new=EncodedCircuit(code,dec,weight,261267+weight);new.load_state_dict(old.state_dict());m.quantum=new.eval()
            start=time.perf_counter();got=m(x);err=float((got-truth).abs().max())
            assert err<2e-5
            panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3,"scores":len(x),"max_score_error":err,"ideal_recovery_rounds":new.rounds,"seconds":time.perf_counter()-start}
    finally:xd.close();zd.close()
    return {"scope":"Inference-only on 16 candidate score vectors under ideal syndrome and abstract gates. QEC numerical stability, not proof-search or hardware acceleration.","checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"target_mask":str(TWELVE_TARGET_MASK),"indices":ids.tolist(),"panels":panels}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=json.loads(a.receipt.read_text());path=Path(r["seeds"]["261264"]["hybrid"]["checkpoint"])
    a.out.write_text(json.dumps(run(path,r["feature_dims"]),indent=2)+"\n")
