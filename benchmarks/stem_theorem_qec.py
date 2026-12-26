"""Replay learned theorem action logits through the selected encoded backend."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from encoded_hybrid_transformer import EncodedCircuit
import stem_theorem_search as t
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.batched_css_sector import NativeBatchParityDecoder

@torch.no_grad()
def run(path):
    torch.set_num_threads(1)
    def load():
        m=t.Ranker("hybrid")
        with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
        return m.eval()
    ex=t.examples(t.dataset()["test"]);ids=np.sort(np.random.default_rng(261263).choice(len(ex),8,replace=False))
    x,n,y=t.batch([ex[i] for i in ids]);truth=load()(x,n);code=parity_twelve_css64()
    xd=NativeFusedPhysicalX7(code,TWELVE_TARGET_MASK);zd=NativePackedZML(code);dec=NativeBatchParityDecoder(xd,zd);panels={}
    try:
        for weight in (1,5):
            m=load();old=m.block2.ffn.circuit;new=EncodedCircuit(code,dec,weight,261263+weight);new.load_state_dict(old.state_dict());m.block2.ffn.circuit=new.eval()
            start=time.perf_counter();got=m(x,n);err=float((got-truth).abs().max());matches=int((got.argmax(-1)==truth.argmax(-1)).sum())
            assert err<2e-5 and matches==len(x)
            panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3,"matched_action_argmaxes":matches,"max_logit_error":err,"ideal_recovery_rounds":new.rounds,"seconds":time.perf_counter()-start}
    finally:xd.close();zd.close()
    return {"scope":"Inference-only on eight proof states; ideal syndrome with abstract circuit gates. Matching learned actions are not necessarily correct; proof kernel remains independent.","checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"target_mask":str(TWELVE_TARGET_MASK),"state_indices":ids.tolist(),"reference_action_matches":int((truth.argmax(-1)==y).sum()),"panels":panels}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),indent=2)+"\n")
