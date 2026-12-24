"""Measure standalone routes including weight generation / loading costs."""
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[v]="3"
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from axiom_gtc.stream_graph import Generated, Shape, run
from scientia_x.causal_compiler import root,improve


def execute():
    rows=[]
    for i,order in enumerate((("dense","common"),("common","dense"))):
        rng=np.random.default_rng(1083+i)
        tokens=rng.integers(0,32000,(4,16))
        tokens[:,:12]=tokens[0,:12]
        batch=tokens.tolist()
        base=root(batch)
        plans={"dense":base,"common":improve(base)}
        row=dict(batch=batch,order=list(order),times={},compute={},hashes={})
        for name in order:
            start=perf_counter_ns()
            values,timing=run(Generated(Shape(),828),batch,[plans[name]])[0]
            elapsed=perf_counter_ns()-start
            row["times"][name]=elapsed
            row["compute"][name]=sum(timing)
            row["hashes"][name]=sha256(values).hexdigest()
        if len(set(row["hashes"].values()))!=1:
            raise ArithmeticError("standalone route mismatch")
        rows.append(row)
        print("batch",i,row["times"],flush=True)
    return dict(parameters=Shape().parameters,seed=828,threads=3,origin="generated",
                rows=rows,speedup=median(r["times"]["dense"]/r["times"]["common"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.parse_args().output.write_text(json.dumps(execute(),indent=2)+"\n")
