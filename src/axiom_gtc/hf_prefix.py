"""Evaluate shared causal prefixes in one Transformers eager attention graph."""
import torch
from scientia_x.causal_compiler import root,improve
from metrology.causal_audit import verify_graph


@torch.inference_mode()
def prefix_logits(model, batch):
    """Return one last-token distribution per prompt with shared weights and positions."""
    if model.training or getattr(model.config,"_attn_implementation",None)!="eager":
        raise ValueError("prefix validation requires eager attention in evaluation mode")
    if model.config.model_type not in ("llama","gpt_neox"):
        raise ValueError("unsupported causal decoder architecture")
    plan=improve(root(batch))
    verify_graph(batch,plan)
    nodes=plan["nodes"]
    if len(nodes)>2048:
        raise ValueError("packed attention-node limit exceeded")
    parameter=next(model.parameters())
    dtype,device=parameter.dtype,parameter.device
    mask=torch.full((len(nodes),len(nodes)),torch.finfo(dtype).min,dtype=dtype,device=device)
    tokens=[]
    depths=[]
    for i,(parent,token) in enumerate(nodes):
        if parent>=0:
            mask[i]=mask[parent]
        mask[i,i]=0
        tokens.append(token)
        depths.append(0 if parent<0 else depths[parent]+1)
    output=model(input_ids=torch.tensor([tokens],device=device),
                 position_ids=torch.tensor([depths],device=device),
                 attention_mask=mask[None,None],use_cache=False)
    return output.logits[0,plan["leaves"]]
