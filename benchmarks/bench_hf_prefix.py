"""Paired CPU comparison of batched and prefix-graph inference on local pretrained weights."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import torch
import transformers
from transformers import AutoModelForCausalLM,AutoTokenizer
from axiom_gtc.hf_prefix import prefix_logits

TEXT = [
    ("The observatory recorded the temperature every hour and the researcher",
     [" compared the new values with the previous record.", " closed the window before leaving the building.",
      " noticed a small discrepancy in the morning readings.", " checked the sensor and repeated the measurement."]),
    ("During the winter the small railway station at the edge of town",
     [" received its first electric train on a Monday.", " had a different timetable for night services.",
      " kept the waiting room open until midnight.", " became a shelter during the storm."]),
    ("A database uses an index to find records quickly when a query",
     [" specifies a column included in that index.", " searches for an exact match in a table.",
      " combines a date filter with an identifier.", " is executed repeatedly with different parameters."])
]


@torch.inference_mode()
def run(path,precision):
    torch.set_num_threads(3)
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,
                                              attn_implementation="eager",dtype=getattr(torch,precision)).eval()
    groups=[[tokenizer.encode(start+end,add_special_tokens=False) for end in ends] for start,ends in TEXT]
    groups.append([groups[i%3][i] for i in range(4)])
    rows=[]
    for index,group in enumerate(groups):
        last=min(map(len,group))-1
        for length in sorted({4,last//2,last}):
            batch=[tokens[:length] for tokens in group]
            target=torch.tensor([tokens[length] for tokens in group])
            elapsed={"dense":[],"prefix":[]}
            for repeat in range(5):
                for name in (("dense","prefix") if repeat%2==0 else ("prefix","dense")):
                    start=perf_counter_ns()
                    if name=="dense":
                        dense=model(torch.tensor(batch),use_cache=False).logits[:,-1]
                    else:
                        packed=prefix_logits(model,batch)
                    dt=perf_counter_ns()-start
                    if repeat:
                        elapsed[name].append(dt)
            delta=(packed-dense).abs().max().item()
            matches=int((packed.argmax(1)==dense.argmax(1)).sum())
            scores=[torch.nn.functional.cross_entropy(t.double(),target,reduction="none") for t in (dense,packed)]
            nll_delta=(scores[0]-scores[1]).abs().max().item()
            if not all(t.isfinite().all() for t in (dense,packed)):
                raise ArithmeticError("nonfinite model output")
            passed=max(delta,nll_delta)<=0.001 and matches==len(batch)
            rows.append(dict(group=index,length=length,batch=batch,target=target.tolist(),ns=elapsed,
                             reference_nll=scores[0].tolist(),compiled_nll=scores[1].tolist(),
                             max_nll_delta=nll_delta,max_logit_delta=delta,top1_matches=matches,passed=passed))
    digests={}
    for file in sorted(path.glob("*.safetensors")):
        with file.open("rb") as stream:
            digests[file.name]=hashlib.file_digest(stream,"sha256").hexdigest()
    return dict(model_type=model.config.model_type,precision=precision,passed=all(r["passed"] for r in rows),
                checkpoint_sha256=digests,
                parameters=sum(p.numel() for p in model.parameters()),torch=str(torch.__version__),
                transformers=transformers.__version__,threads=torch.get_num_threads(),rows=rows,
                speedup=sum(median(r["ns"]["dense"]) for r in rows)/sum(median(r["ns"]["prefix"]) for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--precision",choices=("float32","float64"),default="float32")
    a=p.parse_args()
    result=run(a.checkpoint,a.precision)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    raise SystemExit(0 if result["passed"] else 1)
