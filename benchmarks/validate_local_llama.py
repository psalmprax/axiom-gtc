"""Offline next-token comparison against Transformers for compatible local Llama checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
from axiom_gtc.stream_graph import LocalLlama,run
from scientia_x.causal_compiler import root,improve


def validate(directory, batches):
    import torch
    from transformers import AutoModelForCausalLM
    source=LocalLlama(directory)
    captured=[]
    for sequence in batches:
        if not sequence or any(len(row)<2 for row in sequence):
            raise ValueError("each row needs context plus a target token")
        context=[row[:-1] for row in sequence]
        targets=[row[-1] for row in sequence]
        if any(type(t) is not int or not 0<=t<source.shape.vocab for t in targets):
            raise ValueError("invalid target")
        plan=improve(root(context))
        scores=run(source,context,[plan])[0][0]
        captured.append((context,targets,scores))
    reference=AutoModelForCausalLM.from_pretrained(directory,local_files_only=True,
                 trust_remote_code=False,torch_dtype=torch.float32,attn_implementation="eager").eval()
    errors=[]
    with torch.inference_mode():
        for context,targets,scores in captured:
            expected=reference(torch.tensor(context),use_cache=False).logits[:,-1].float().cpu().numpy()
            def nll(logits):
                values=logits.astype(np.float64)
                return np.logaddexp.reduce(values,axis=1)-values[np.arange(len(targets)),targets]
            errors.append(dict(max_logit_error=float(np.max(abs(expected-scores))),
                       matches=int(sum(expected.argmax(1)==scores.argmax(1))),count=len(targets),
                       reference_nll=nll(expected).tolist(),compiler_nll=nll(scores).tolist()))
    if not errors:
        raise ValueError("empty evaluation")
    return dict(parameters=source.parameters,batches=errors,passed=all(
        r["max_logit_error"]<=0.001 and r["matches"]==r["count"] and
        max(abs(a-b) for a,b in zip(r["reference_nll"],r["compiler_nll"]))<=0.001 for r in errors))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("checkpoint","batches","output"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    result=validate(a.checkpoint,json.loads(a.batches.read_text()))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    raise SystemExit(0 if result["passed"] else 1)
