"""Full last-token inference for progressively rewritten causal graphs."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "3"
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
from axiom_gtc.stream_graph import Generated, LocalLlama, Shape, run
from scientia_x.causal_compiler import root, improve
from metrology.causal_audit import verify_graph


def execute(source, batch):
    plans = [root(batch)]
    for _ in range(3):
        plans.append(improve(plans[-1]))
    for p in plans:
        verify_graph(batch,p)
    t = time.perf_counter()
    outputs = run(source, batch, plans, progress=lambda n: print("layer", n, file=sys.stderr,flush=True))
    elapsed = time.perf_counter()-t
    ref = outputs[0][0]
    records = []
    for p,(out,times) in zip(plans,outputs):
        err = float(abs(ref-out).max())
        agreement = int((ref.argmax(1)==out.argmax(1)).sum())
        records.append(dict(plan=p, ns=times, compute_seconds=sum(times)/1e9,
                            logit_sha256=hashlib.sha256(out).hexdigest(),
                            max_abs=err, matching_tokens=agreement,
                            qualified=err<=1e-4 and agreement==len(batch)))
    return dict(shape=asdict(source.shape),parameters=getattr(source,'parameters',source.shape.parameters),batch=batch,
                origin="generated" if isinstance(source,Generated) else "local_checkpoint",
                seed=getattr(source,"seed",None), total_seconds=elapsed, threads=3,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                records=records)


def suite(directory):
    """Three shared-prefix batches and a separate no-overlap negative control."""
    from metrology.graph_admission import admit
    directory.mkdir(parents=True,exist_ok=True)
    reports=[]
    for j,shared in enumerate((12,12,12,0)):
        if j==0:
            b=[list(range(12))+[12+i,21+i,28+i,34+i] for i in range(4)]
        else:
            rng=np.random.default_rng(952+j)
            tokens=rng.integers(0,32000,(4,16))
            tokens[:,:shared]=tokens[0,:shared]
            b=tokens.tolist()
        r=execute(Generated(Shape(),828),b)
        (directory/f"large-{j}.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
        reports.append(r)
    result=admit(reports[:3])
    (directory/"admission.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["selected"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--large",action="store_true")
    mode.add_argument("--suite",action="store_true")
    mode.add_argument("--checkpoint",type=Path)
    mode.add_argument("--llama2-binary",type=Path)
    parser.add_argument("--token-batch",type=Path)
    a=parser.parse_args()
    if a.suite:
        if a.token_batch:
            parser.error("--suite uses its own fixed suite")
        suite(a.output)
        raise SystemExit(0)
    shape=Shape() if a.large else Shape(128,4,320,4,512)
    if a.llama2_binary:
        from axiom_gtc.llama2_binary import Llama2Binary
        source = Llama2Binary(a.llama2_binary)
    else:
        source=LocalLlama(a.checkpoint) if a.checkpoint else Generated(shape,828)
    batch=(json.loads(a.token_batch.read_text()) if a.token_batch else
           [list(range(12))+[12+i,21+i,28+i,34+i] for i in range(4)])
    report=execute(source,batch)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for r in report["records"]:
        print(r["plan"]["pass_name"],r["compute_seconds"],r["max_abs"],r["qualified"])
