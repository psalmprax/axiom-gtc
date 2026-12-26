"""Replay trained equation proposals through the selected encoded circuit."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from encoded_hybrid_transformer import EncodedCircuit
import stem_equation_discovery as eq
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.batched_css_sector import NativeBatchParityDecoder

def run(path):
    torch.set_num_threads(1)
    def load():
        m=eq.sparse_quantum_transformer("hybrid")
        with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
        return m.eval()
    test=eq.dataset()["test"];rng=np.random.default_rng(261238)
    ids=[int(rng.choice([i for i,r in enumerate(test) if r[2]==cat])) for cat in ("seen_equation","unseen_equation","ambiguous","inconsistent")]
    rows=[test[i] for i in ids];truth=eq.proposals(load(),rows)
    code=parity_twelve_css64();xd=NativeFusedPhysicalX7(code,TWELVE_TARGET_MASK);zd=NativePackedZML(code);dec=NativeBatchParityDecoder(xd,zd);panels={}
    try:
        for weight in (1,5):
            m=load();old=m.block2.ffn.circuit
            new=EncodedCircuit(code,dec,weight,261238+weight);new.load_state_dict(old.state_dict());m.block2.ffn.circuit=new.eval()
            start=time.perf_counter();got=eq.proposals(m,rows)
            assert got==truth
            panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3,"proposals":got,"ideal_recovery_rounds":new.rounds,"seconds":time.perf_counter()-start}
    finally:xd.close();zd.close()
    return {"scope":"Actual trained equation proposal inference replay, not training, using ideal syndrome and abstract gates. Matching proposals need not be correct equation proposals; exact verifier remains independent.","target_mask":str(TWELVE_TARGET_MASK),"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"rows":ids,"targets":[row[1] for row in rows],"baseline_proposals":truth,"panels":panels}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),indent=2)+"\n")
