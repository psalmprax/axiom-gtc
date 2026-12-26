"""Frozen trained hybrid checkpoint ablation; not a retrained classical baseline."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import stem_structured_curriculum as stem

class ZeroQuantumReadout(nn.Module):
    def forward(self,x):
        return x.new_zeros((*x.shape[:-1],8))

class ConstantCircuit(nn.Module):
    def __init__(self,circuit):
        super().__init__();self.circuit=circuit
    def forward(self,x):
        return self.circuit(torch.zeros_like(x))

def run(receipt):
    torch.set_num_threads(1)
    results={}
    for seed,arms in receipt["seeds"].items():
        row={}
        for fmt in ("aligned","raw"):
            arm=arms["hybrid_"+fmt];m=stem.sparse_quantum_transformer("hybrid")
            with np.load(arm["checkpoint"]) as data:m.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
            rows=stem.dataset(fmt)["fresh_test"]
            full=stem.evaluate(m,rows,True)
            if full["exact"]!=arm["metrics"]["fresh_test"]["exact"]:raise ValueError("baseline replay drift")
            original=m.block2.ffn.circuit
            m.block2.ffn.circuit=ConstantCircuit(original)
            constant=stem.evaluate(m,rows,True)
            m.block2.ffn.circuit=original
            m.block2.ffn.qout=ZeroQuantumReadout()
            ablated=stem.evaluate(m,rows,True)
            row[fmt]={"full":full,"quantum_input_zeroed":constant,"quantum_readout_zeroed":ablated}
        results[seed]=row
    return {"scope":"Inference-only on frozen trained hybrid; First replaces circuit input with zero while retaining trained angles and readout; second replaces entire learned quantum readout (including bias) with zeros. Shows dependency on the learned branch, not quantum advantage over retrained classical models.", "seeds":results}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(json.loads(a.receipt.read_text())),indent=2)+"\n")
