"""Trained-weight compression & roofline admission benchmark (d=64 L2 vs d=256 L3-spilling).

Evaluates FP32 blocked, FP16 blocked, INT8 blocked, and INT8+FP16-head blocked on real
trained byte-transformer weights against the exact Evidence admission gate:
agreement >= 0.98, NLL delta <= 0.005, weight_bytes < dense, paired speed >= 1.25x, no p95 regression.
Both dense and compressed predictions must also beat constant and unigram baselines.
"""
from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from axiom_gtc.byte_decoder import pretrain
from axiom_gtc.guarded_projection import Evidence, quality
from axiom_gtc.native_byte import NativeDecoder

ROOT = Path(__file__).resolve().parents[1] / "docs"


def evaluation_windows(train_bytes, eval_docs, context):
    """Freeze and validate the actual timed inputs before training anything."""
    if (type(context) is not int or not 2 <= context <= 4096 or
            not isinstance(train_bytes, bytes) or len(train_bytes) <= context or
            not isinstance(eval_docs, Mapping) or len(eval_docs) < 2):
        raise ValueError("need training data and at least two evaluation documents")
    windows = {}
    seen = set()
    size = context + 1
    for name, data in eval_docs.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(data, bytes):
            raise ValueError("invalid evaluation document")
        rows = [data[i:i+size] for i in range(0, min(len(data)-context, 20*size), size)]
        if len(set(rows)) < 15:
            raise ValueError(f"{name} requires at least 15 distinct complete windows")
        if any(row in train_bytes or row in seen for row in rows):
            raise ValueError(f"{name} overlaps training or another evaluation corpus")
        seen.update(rows)
        windows[name] = rows
    return windows


def prediction_metrics(logits, labels, unigram):
    """Compare next-byte prediction with baselines that ignore the context."""
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if (x.shape != (len(y), 256) or not len(y) or not np.isfinite(x).all()
            or y.ndim != 1 or y.dtype.kind not in 'iu' or y.min() < 0 or y.max() > 255):
        raise ValueError("invalid prediction data")
    top = x.argmax(axis=1)
    accuracy = float(np.mean(top == y))
    constant = float(np.bincount(y).max() / len(y))
    z = x - x.max(axis=1, keepdims=True)
    nll = float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(y)), y]))
    independent = float(-np.log(unigram[y]).mean())
    counts = np.bincount(top)
    return dict(tokens=len(y), accuracy=accuracy, constant_accuracy=constant,
                nll=nll, unigram_nll=independent, distinct_predictions=int(np.count_nonzero(counts)),
                most_common_share=float(counts.max()/len(y)),
                passed=accuracy > constant and nll < independent)


def eval_config(name, train_bytes, eval_docs, *, width, layers, context=48, steps=400,
                batch=8, seed=814, learning_rate=.002):
    windows = evaluation_windows(train_bytes, eval_docs, context)
    counts = np.bincount(np.frombuffer(train_bytes, dtype=np.uint8), minlength=256) + 1
    unigram = counts / counts.sum()
    t0 = perf_counter_ns()
    w, loss = pretrain(train_bytes, width=width, context=context, layers=layers, steps=steps,
                       batch=batch, seed=seed, learning_rate=learning_rate)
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
    reference = {}
    for doc_name, rows in windows.items():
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
        dense = prediction_metrics(outs["fp32"], labels, unigram)
        reference[doc_name] = dict(dense, windows=len(rows),
                                   input_sha256=sha256(b"".join(rows)).hexdigest())
        for cand in results:
            metrics = prediction_metrics(outs[cand], labels, unigram)
            agree, delta = quality(outs["fp32"], outs[cand], labels)
            ev = Evidence(("scale-v2", width, layers), doc_name, tuple(timings["fp32"]), tuple(timings[cand]),
                          agree, delta, routes[cand].weight_bytes)
            evidence_passed = ev.passes(limit)
            results[cand].append(dict(
                corpus=doc_name,
                agreement=agree,
                nll_delta=delta,
                ratio=float(np.median(np.divide(timings["fp32"], timings[cand]))),
                fp32_med_ms=float(np.median(timings["fp32"])),
                cand_med_ms=float(np.median(timings[cand])),
                fp32_p95_ms=float(np.quantile(timings["fp32"], 0.95)),
                cand_p95_ms=float(np.quantile(timings[cand], 0.95)),
                prediction=metrics,
                evidence_passed=evidence_passed,
                passed=dense["passed"] and metrics["passed"] and evidence_passed,
            ))
    return dict(
        name=name,
        width=width,
        layers=layers,
        params=sum(a.size for a in w.values()),
        train_steps=steps,
        train_sha256=sha256(train_bytes).hexdigest(),
        seed=seed, context=context, batch=batch, learning_rate=learning_rate,
        train_seconds=round(train_s, 3),
        first_nll=float(np.mean(loss[:10])),
        last_nll=float(np.mean(loss[-10:])),
        weight_bytes={k: routes[k].weight_bytes for k in keys},
        reference=reference,
        admitted={c: len(rows) == len(windows) >= 2 and all(r["passed"] for r in rows)
                  for c, rows in results.items()},
        corpora=results,
    )


def run():
    names = [
        "discrimination.md", "indexed_planning.md", "interval_policy.md",
        "validated_routes.md", "packed_decode_resolution.md", "optimal_design_packed_network.md",
        "byte_and_continuous.md",
    ]
    docs = {n: (ROOT / n).read_bytes() for n in names}
    train_bytes = b"\n".join(docs[n] for n in names[:3])
    eval_docs = {n: docs[n] for n in names[3:]}
    return [
        eval_config("d64_L2_L2resident", train_bytes, eval_docs, width=64, layers=2, steps=400, batch=8),
        eval_config("d256_L4_L3spilling", train_bytes, eval_docs, width=256, layers=4,
                    steps=400, batch=4, learning_rate=.0005),
    ]


def repeat_summary(runs):
    """Combine local benchmark reruns without choosing the best timing."""
    if len(runs) < 2 or not runs[0] or any(len(r) != len(runs[0]) for r in runs):
        raise ValueError("need at least two complete runs")
    summary = {}
    for trials in zip(*runs, strict=True):
        base = trials[0]
        name = base['name']
        keys = ('name','width','layers','train_sha256','train_steps','learning_rate',
                'batch','seed','context','weight_bytes')
        routes = {'fp16', 'int8', 'int8_fp16head'}
        corpora = {k:v['input_sha256'] for k,v in base['reference'].items()}
        if name in summary or len(set(corpora.values())) < 2:
            raise ValueError("invalid or duplicate workload")
        for trial in trials:
            if (any(trial[k] != base[k] for k in keys)
                    or {k:v['input_sha256'] for k,v in trial['reference'].items()} != corpora
                    or set(trial['corpora']) != routes or set(trial['admitted']) != routes):
                raise ValueError("inconsistent benchmark configuration")
            for rows in trial['corpora'].values():
                if len(rows) != len(corpora) or {r['corpus'] for r in rows} != set(corpora):
                    raise ValueError("incomplete corpus results")
        summary[name] = {
            mode: all(t['admitted'][mode] and
                      all(r['passed'] and t['reference'][r['corpus']]['passed']
                          for r in t['corpora'][mode]) for t in trials)
            for mode in sorted(routes)
        }
    return dict(repeats=len(runs), admitted_every_run=summary, runs=runs)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    result = run() if args.repeats == 1 else repeat_summary([run() for _ in range(args.repeats)])
    print(json.dumps(result, indent=2, allow_nan=False))
