"""Replay canonical trained STEM programs through the selected encoded backend."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from encoded_hybrid_transformer import EncodedCircuit
import stem_advanced_curriculum as c
import stem_advanced_canonical as ca
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.batched_css_sector import NativeBatchParityDecoder

def run(path):
    torch.set_num_threads(1)
    def load():
        m=c.PlanTransformer("hybrid")
        with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
        return m.eval()
    rows=ca.parts()["test"]
    tasks=("second_derivative","distance_sq","kinetic","determinant")
    sample=[next(r for r in rows if r[2]==task) for task in tasks]
    truth=c.predict(load(),sample)
    code=parity_twelve_css64();xd=NativeFusedPhysicalX7(code,TWELVE_TARGET_MASK);zd=NativePackedZML(code);dec=NativeBatchParityDecoder(xd,zd);panels={}
    try:
        for weight in (1,5):
            m=load();old=m.block2.ffn.circuit
            new=EncodedCircuit(code,dec,weight,261252+weight);new.load_state_dict(old.state_dict());m.block2.ffn.circuit=new.eval()
            start=time.perf_counter();got=c.predict(m,sample)
            assert got==truth
            panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3,"plans":got,"ideal_recovery_rounds":new.rounds,"seconds":time.perf_counter()-start}
    finally:xd.close();zd.close()
    return {"scope":"Actual canonical plan-model inference with ideal syndromes, no physical noisy extraction or QPU training claim.","checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"target_mask":str(TWELVE_TARGET_MASK),"tasks":tasks,"correct_unencoded":sum(p==r[1] for p,r in zip(truth,sample)),"baseline_plans":truth,"panels":panels}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),indent=2)+"\n")
