"""Cross-check the binary adapter and GQA/tied Safetensors reader with Transformers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from axiom_gtc.llama2_binary import Llama2Binary
from validate_local_llama import validate
from bench_stories_reference import PINS


def run(weights):
    if sha256(weights.read_bytes()).hexdigest()!=PINS[0]:
        raise ValueError("unexpected TinyStories checkpoint")
    source=Llama2Binary(weights)
    cfg=source.shape
    with tempfile.TemporaryDirectory() as work:
        model=LlamaForCausalLM(LlamaConfig(hidden_size=cfg.width,intermediate_size=cfg.hidden,
              num_hidden_layers=cfg.depth,num_attention_heads=cfg.heads,num_key_value_heads=4,
              vocab_size=cfg.vocab,max_position_embeddings=source.limit,rms_norm_eps=cfg.eps,
              tie_word_embeddings=True)).eval()
        state={}
        for name,value in model.state_dict().items():
            data=source.tensors[name]
            if name.endswith((".k_proj.weight",".v_proj.weight")):
                data=data.reshape(4,2,cfg.width//cfg.heads,cfg.width)[:,0].reshape(value.shape)
            state[name]=torch.from_numpy(data.copy())
        model.load_state_dict(state,strict=True)
        model.save_pretrained(work,safe_serialization=True)
        batches=[[[1,12,250,42,180],[1,12,250,13,140],[1,12,78,22,18]],
                 [[1,22,41,12],[2,34,11,45],[8,3,4,50]]]
        report=validate(Path(work),batches)
        report["original_checkpoint_sha256"]=PINS[0]
        return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=run(args.weights)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    raise SystemExit(0 if result["passed"] else 1)
