"""Measure frozen second-generation decisions on previously unused windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from bench_tile_study import (os, DOCS, FILES, pretrain, NativeDecoder, Prefill, runtime,
                              identity, read_history, dispatch, selection)
import numpy as np
from axiom_gtc.tile_study import digest


def run(directory):
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[len(cpus)//2]})
    summary = json.loads((directory/"summary.json").read_text())
    if runtime()[1] != summary["binary"]:
        raise ValueError("the measured binary must be the same")
    docs = [(DOCS/(name+".md")).read_bytes() for name in FILES]
    train = b"\n".join(docs[:3])
    source = (DOCS/"optimal_design_packed_network.md").read_bytes()
    results = []
    rng = np.random.default_rng(81445)
    for width, layers, batch, lr in [(64, 2, 8, .002), (256, 4, 4, .0005)]:
        w, _ = pretrain(train, width=width, layers=layers, context=48, batch=batch,
                        learning_rate=lr, steps=400, seed=summary["training_seed"])
        d = NativeDecoder(w, packed=True, blocked=True, int8=True)
        for bits in sorted({256, runtime()[0].prefill_caps()}, reverse=True):
            session = Prefill(d, bits=bits)
            for n in (35, 43, 48):
                key = identity(session, n)
                history = read_history(directory, key)
                if len(history) != 2:
                    raise ValueError("missing frozen decision")
                route = selection(history, key)
                selected = dispatch(session, n, directory)
                control = (1,)*n
                methods = (lambda x: session(x, control), selected)
                # Warm the two call paths outside the test pool.
                for method in methods:
                    d.reset()
                    method(bytes(n))
                prompts = {}
                for start in range(19, len(source)-n+1, n):
                    x = source[start:start+n]
                    if not any(x in s for s in docs) and x not in train:
                        prompts[sha256(x).hexdigest()] = x
                    if len(prompts) == 24:
                        break
                if len(prompts) != 24:
                    raise ValueError("too few distinct windows")
                pairs = []
                first = rng.permutation([0, 1]*12)
                for i, idx in enumerate(rng.permutation(list(prompts))):
                    times = [0, 0]
                    signatures = []
                    for j in (int(first[i]), 1-int(first[i])):
                        d.reset()
                        d._kv.fill(0)
                        start = perf_counter_ns()
                        y = methods[j](prompts[idx])
                        times[j] = perf_counter_ns()-start
                        h = sha256(y)
                        h.update(d._kv)
                        signatures.append(h.hexdigest())
                    if signatures[0] != signatures[1]:
                        raise ArithmeticError("deployed output mismatch")
                    pairs.append(dict(input=str(idx), first=int(first[i]), ns=times, output=signatures))
                ratios = [r["ns"][0]/r["ns"][1] for r in pairs]
                results.append(dict(key=key, history_digest=digest(history), selected=route, pairs=pairs, speedup=median(ratios),
                                    wins=sum(v>1 for v in ratios)))
    return dict(document=sha256(source).hexdigest(), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(run(parser.parse_args().directory), indent=2, allow_nan=False))
