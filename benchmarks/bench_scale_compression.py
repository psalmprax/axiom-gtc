"""Trained-weight compression & roofline admission benchmark (d=64 L2 vs d=256 L3-spilling).

Evaluates FP32 blocked, FP16 blocked, INT8 blocked, and INT8+FP16-head blocked on real
trained byte-transformer weights against the exact Evidence admission gate:
agreement >= 0.98, NLL delta <= 0.005, weight_bytes < dense, paired speed >= 1.25x, no p95 regression.
"""
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from axiom_gtc.byte_decoder import pretrain
from axiom_gtc.guarded_projection import Evidence, quality
from axiom_gtc.native_byte import NativeDecoder

ROOT = Path(__file__).resolve().parents[1] / "docs"


def eval_config(name, train_bytes, eval_docs, *, width, layers, context=48, steps=400, batch=8, seed=814):
    t0 = perf_counter_ns()
    w, loss = pretrain(train_bytes, width=width, context=context, layers=layers, steps=steps, batch=batch, seed=seed)
    train_s = (perf_counter_ns() - t0) / 1e9
    routes = {
        "fp32": NativeDecoder(w, packed=False, blocked=True),
        "fp16": NativeDecoder(w, packed=True, blocked=True),
        "int8": NativeDecoder(w, packed=True, blocked=True, int8=True),
        "int8_fp16head": NativeDecoder(w, packed=True, blocked=True, int8=True, keep_head_fp16=True),
    }
    keys = list(routes)
    limit = routes["fp32"].weight_bytes - 1
    results = {k: [] for k in keys if k != "fp32"}
    for doc_name, data in eval_docs.items():
        rows = [data[i : i + context + 1] for i in range(0, len(data) - context, context + 1)][:20]
        outs = {k: [] for k in keys}
        timings = {k: [] for k in keys}
        labels = []
        for i, row in enumerate(rows):
            labels.extend(row[1:])
            rot = keys[i % len(keys) :] + keys[: i % len(keys)]
            for k in rot:
                dec = routes[k]
                dec.reset()
                ts = perf_counter_ns()
                logits = [dec.step(t) for t in row[:-1]]
                timings[k].append((perf_counter_ns() - ts) / 1e6)
                outs[k].extend(logits)
        for cand in ("fp16", "int8", "int8_fp16head"):
            agree, delta = quality(outs["fp32"], outs[cand], labels)
            ev = Evidence(("scale-v1", width, layers), doc_name, tuple(timings["fp32"]), tuple(timings[cand]),
                          agree, delta, routes[cand].weight_bytes)
            results[cand].append(dict(
                corpus=doc_name,
                agreement=agree,
                nll_delta=delta,
                ratio=float(np.median(np.divide(timings["fp32"], timings[cand]))),
                fp32_med_ms=float(np.median(timings["fp32"])),
                cand_med_ms=float(np.median(timings[cand])),
                fp32_p95_ms=float(np.quantile(timings["fp32"], 0.95)),
                cand_p95_ms=float(np.quantile(timings[cand], 0.95)),
                passed=ev.passes(limit),
            ))
    return dict(
        name=name,
        width=width,
        layers=layers,
        params=sum(a.size for a in w.values()),
        train_steps=steps,
        train_seconds=round(train_s, 3),
        first_nll=float(np.mean(loss[:10])),
        last_nll=float(np.mean(loss[-10:])),
        weight_bytes={k: routes[k].weight_bytes for k in keys},
        admitted={c: all(r["passed"] for r in results[c]) for c in results},
        corpora=results,
    )


def run():
    names = [
        "discrimination.md", "indexed_planning.md", "interval_policy.md",
        "validated_routes.md", "packed_decode_resolution.md", "optimal_design_packed_network.md",
    ]
    docs = {n: (ROOT / n).read_bytes() for n in names}
    train_bytes = b"\n".join(docs[n] for n in names[:3])
    eval_docs = {n: docs[n] for n in names[3:]}
    return [
        eval_config("d64_L2_L2resident", train_bytes, eval_docs, width=64, layers=2, steps=400, batch=8),
        eval_config("d256_L4_L3spilling", train_bytes, eval_docs, width=256, layers=4, steps=60, batch=4),
    ]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
