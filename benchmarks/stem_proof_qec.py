"""Replay learned local proof primitives on the 64-data/12-logical simulator."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from encoded_hybrid_transformer import EncodedCircuit
import stem_proof_composition as c
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.batched_css_sector import NativeBatchParityDecoder

def run(path):
    torch.set_num_threads(1)
    def load():
        m=c.Model("hybrid")
        with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
        return m.eval()
    truth=c.inferred(load());code=parity_twelve_css64();xd=NativeFusedPhysicalX7(code,TWELVE_TARGET_MASK);zd=NativePackedZML(code);dec=NativeBatchParityDecoder(xd,zd);panels={}
    try:
        for weight in (1,5):
            m=load();old=m.block2.ffn.circuit;new=EncodedCircuit(code,dec,weight,261258+weight)
            new.load_state_dict(old.state_dict());m.block2.ffn.circuit=new.eval()
            start=time.perf_counter();got=c.inferred(m)
            assert got==truth
            panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3,"matched_cells":len(got),"ideal_recovery_rounds":new.rounds,"seconds":time.perf_counter()-start}
    finally:xd.close();zd.close()
    return {"scope":"Actual trained proof primitive model inference on selected 64-data/12-logical simulator with ideal syndrome; not physical extraction or proof of quantum superiority.","checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"target_mask":str(TWELVE_TARGET_MASK),"baseline_correct":sum(truth[q]==v for q,v in c.local()),"panels":panels}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),indent=2)+"\n")
