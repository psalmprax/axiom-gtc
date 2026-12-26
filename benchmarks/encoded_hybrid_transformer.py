"""Replay a trained hybrid Transformer through the actual 64/12 encoded backend."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import hybrid_quantum_transformer as base
from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer,TorchQuantumFeatures
from axiom_gtc.quantum_next_token import QuantumFeatures,QUBITS
from axiom_gtc.parity_adaptive_css64 import parity_adaptive_css64,ADAPTIVE_TARGET_MASK
from axiom_gtc.batched_css_sector import BatchedCSSSector,NativeBatchParityDecoder
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_zml32 import NativePackedZML

ROOT=Path(__file__).resolve().parents[1]
SEED=261236
class EncodedCircuit(TorchQuantumFeatures):
    def __init__(self,code,decoder,weight,seed):
        super().__init__();self.code=code;self.decoder=decoder;self.weight=weight;self.rng=np.random.default_rng(seed);self.rounds=0

    def forward(self,x):
        self._domain(x)
        if torch.is_grad_enabled() or x.device.type!="cpu":raise ValueError("encoded experiment is CPU inference only")
        data=x.detach().numpy().astype(np.float64);theta=self.theta.detach().numpy().astype(np.float64)
        n=len(data);q=BatchedCSSSector(self.code,n,tuple(range(8)))
        def ry(t):
            c,s=np.cos(t/2),np.sin(t/2)
            return np.stack((np.stack((c,-s),axis=-1),np.stack((s,c),axis=-1)),axis=-2)
        cx=np.eye(4)[[0,3,2,1]]
        def step(u,sites):
            q.logical(u,sites)
            if self.weight:
                x=np.array([sum(1<<int(i) for i in self.rng.choice(64,self.weight,replace=False)) for _ in range(n)],np.uint64)
                z=np.array([sum(1<<int(i) for i in self.rng.choice(64,3,replace=False)) for _ in range(n)],np.uint64)
                q.pauli(x,z)
                if q.correct(self.decoder) is None:raise AssertionError("bounded recovery abstained")
                self.rounds+=n
        for j in range(QUBITS):step(ry(np.pi*data[:,j]/2),(QUBITS-1-j,))
        for layer in range(2):
            for j in range(QUBITS):step(ry(theta[layer*QUBITS+j]),(QUBITS-1-j,))
            for start in (layer%2,1-layer%2):
                for j in range(start,QUBITS-1,2):step(cx,(QUBITS-1-j,QUBITS-2-j))
        if np.any(q.fixed):raise AssertionError("unexpected fixed logical population")
        ref=QuantumFeatures();v=q.state
        diag=(abs(v)**2)@ref.diagonal
        flip=np.stack([np.sum((v.conj()*v[:,p]).real,axis=1) for p in ref.flip],axis=1)
        return torch.from_numpy(np.concatenate((diag,flip),axis=1)).to(dtype=x.dtype)

def load(checkpoint):
    model=HybridQuantumTransformer("hybrid")
    with np.load(checkpoint) as data:model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return model.eval()

def metric(logits,y,valid):
    loss=F.cross_entropy(logits[valid],y[valid],reduction="sum")
    return base.metrics(float(loss),int(((logits.argmax(-1)==y)&valid).sum()),int(valid.sum()))

@torch.no_grad()
def run(checkpoint):
    code=parity_adaptive_css64();xdec=NativeBCHX(code,spectator_x_mask=ADAPTIVE_TARGET_MASK,hybrid_radius=2,physical_min_weight=True);zdec=NativePackedZML(code);decoder=NativeBatchParityDecoder(xdec,zdec)
    parts,_=base.data();x,y,valid=base.blocks(parts[2])
    ids=np.sort(np.random.default_rng(SEED).choice(len(x),4,replace=False));x=torch.from_numpy(x[ids]);y=torch.from_numpy(y[ids]);valid=torch.from_numpy(valid[ids])
    ref=load(checkpoint);truth=ref(x);panels={}
    for weight in (0,1,5):
        m=load(checkpoint);old=m.block2.ffn.circuit
        new=EncodedCircuit(code,decoder,weight,SEED+weight);new.load_state_dict(old.state_dict());m.block2.ffn.circuit=new.eval()
        t=time.perf_counter();v=m(x);seconds=time.perf_counter()-t
        err=float((v-truth).abs().max());matches=int(((v.argmax(-1)==truth.argmax(-1))&valid).sum())
        assert err<2e-5 and matches==int(valid.sum())
        panels[str(weight)]={"physical_X_weight":weight,"physical_Z_weight":3 if weight else 0,"token_circuits":int(x.numel()),"abstract_gates_each":38,"ideal_recovery_rounds":new.rounds,"max_logit_error":err,"argmax_matches":matches,"metric":metric(v,y,valid),"seconds":seconds}
    xdec.close();zdec.close()
    files=["src/axiom_gtc/hybrid_quantum_transformer.py","src/axiom_gtc/batched_css_sector.py","src/axiom_gtc/native_bchx.py","src/axiom_gtc/native_zml32.py","src/axiom_gtc/parity_adaptive_css64.py","benchmarks/hybrid_quantum_transformer.py","benchmarks/encoded_hybrid_transformer.py"]
    return {"checkpoint_path":str(Path(checkpoint).resolve().relative_to(ROOT)),"checkpoint_sha256":hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),"source_sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},"target_mask":str(ADAPTIVE_TARGET_MASK),"chosen_test_blocks":ids.tolist(),"targets":int(valid.sum()),"baseline":metric(truth,y,valid),"panels":panels,
      "scope":"Actual trained hybrid Transformer with only its quantum FFN circuit replayed on the 64-data/12-logical affine sector (8 active logical sites). Identical checkpoint; ideal syndrome with two actual native decoders after each abstract gate. Conditioned fixed-weight data fault panels, no noisy extraction, hardware, logical gadget compilation, or training advantage claimed."}

if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.checkpoint),indent=2)+"\n")
