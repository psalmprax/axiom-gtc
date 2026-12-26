"""Replay a trained STEM model on the latest selected 64-data/12-logical code."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from encoded_hybrid_transformer import EncodedCircuit
import stem_structured_curriculum as stem
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.batched_css_sector import NativeBatchParityDecoder

@torch.no_grad()
def run(path):
    torch.set_num_threads(1)
    def load():
        m=stem.sparse_quantum_transformer("hybrid")
        with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
        return m.eval()
    rows=stem.dataset("aligned")["fresh_test"]
    rng=np.random.default_rng(261229)
    ids=np.sort(rng.choice(len(rows),8,replace=False))
    tokens,labels=stem.tensorize([rows[i] for i in ids])
    valid=labels!=-100
    truth=load()(tokens);code=parity_twelve_css64()
    xd=NativeFusedPhysicalX7(code,TWELVE_TARGET_MASK);zd=NativePackedZML(code);dec=NativeBatchParityDecoder(xd,zd)
    panels={}
    try:
        for weight in (0,1,5):
            m=load();old=m.block2.ffn.circuit
            new=EncodedCircuit(code,dec,weight,261229+weight)
            new.load_state_dict(old.state_dict());m.block2.ffn.circuit=new.eval()
            start=time.perf_counter();v=m(tokens);seconds=time.perf_counter()-start
            err=float((v-truth).abs().max());matches=int(((v.argmax(-1)==truth.argmax(-1))&valid).sum())
            assert err<2e-5 and matches==int(valid.sum())
            panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3 if weight else 0,"circuit_calls":len(ids)*4,"abstract_gates_each":38,"ideal_recovery_rounds":new.rounds,"max_logit_error":err,"matched_answer_token_argmaxes":matches,"seconds":seconds}
    finally:xd.close();zd.close()
    return {"checkpoint_path":str(path),"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"target_mask":str(TWELVE_TARGET_MASK),"chosen_fresh_test_rows":ids.tolist(),"targets":int(valid.sum()),"panels":panels,"scope":"Inference-only replay of actual trained sparse-anchor quantum circuit on 64 data / 12 logical code; eight logical sites active. Fixed-weight data injections with ideal syndrome; no physical extraction, noisy logical gadget implementation, or training advantage claimed."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),indent=2)+"\n")
