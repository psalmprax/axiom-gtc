"""Reproduce the two-generation prompt experiment with four local checkouts."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from axiom_gtc.byte_decoder import pretrain
from axiom_gtc.tile_prefill import Prefill, NativeDecoder, runtime
from axiom_gtc.tile_study import study, dispatch, read_history, identity, selection

DOCS = Path(__file__).resolve().parents[1]/"docs"
FILES = ["discrimination", "indexed_planning", "interval_policy", "validated_routes",
         "byte_and_continuous", "scale_compression"]


def fixtures(docs, n):
    train = b"\n".join(docs[:3])
    used = set()
    def take(data, count):
        rows = []
        for pos in range(13, len(data)-n+1, n):
            x = data[pos:pos+n]
            if x not in used and x not in train:
                used.add(x)
                rows.append(x)
            if len(rows) == count:
                return rows
        raise ValueError("insufficient unique documents")
    cal = take(docs[3][1100:], 16)
    return [(cal[:8], take(docs[4], 24)), (cal[8:], take(docs[5], 24))]


def run(directory):
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("use an empty directory for independent replication")
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[len(cpus)//2]})
    start = perf_counter_ns()
    lib, binary = runtime()
    build = perf_counter_ns()-start
    docs = [(DOCS/(name+".md")).read_bytes() for name in FILES]
    train = b"\n".join(docs[:3])
    results = []
    for width, layers, batch, lr in [(64, 2, 8, .002), (256, 4, 4, .0005)]:
        w, _ = pretrain(train, width=width, layers=layers, context=48, batch=batch,
                        learning_rate=lr, steps=400, seed=815)
        decoder = NativeDecoder(w, packed=True, blocked=True, int8=True)
        for bits in sorted({256, lib.prefill_caps()}, reverse=True):
            session = Prefill(decoder, bits=bits)
            for n in (35, 43, 48):
                for i, (cal, test) in enumerate(fixtures(docs, n)):
                    start = perf_counter_ns()
                    r = study(session, cal, test, directory, seed=3500+n*2+i, budget=8)
                    r["experiment_ns"] = perf_counter_ns()-start
                    key = identity(session, n)
                    saved = read_history(directory, key)
                    if len(saved) != i+1 or selection(saved, key) != r["selected"]:
                        raise ArithmeticError("plan reload failed")
                    x = test[-1]
                    decoder.reset()
                    expected = b"".join(decoder.step(v).tobytes() for v in x)
                    tail = decoder.step(77).tobytes() if n < 48 else None
                    decoder.reset()
                    got = dispatch(session, n, directory)(x)
                    if (expected != got.tobytes() or
                            (tail is not None and decoder.step(77).tobytes() != tail)):
                        raise ArithmeticError("deployment differs")
                    decoder.reset()
                    results.append(r)
                    print(width, bits, n, i, r["winner"], r["proposed"],
                          *[round(r[m]["speedup"], 3) for m in ("fixed", "trial", "against_fixed")],
                          flush=True)
    metadata = dict(training_seed=815, build_ns=build, binary=binary, results=results,
                    docs={k: hashlib.sha256(v).hexdigest() for k, v in zip(FILES, docs)})
    (directory/"summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
