"""Lossless layout and shared-prefix study, using the four trusted checkouts."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import median, mean
from time import perf_counter_ns as clock
import numpy as np
from axiom_gtc.byte_decoder import pretrain
from axiom_gtc.native_byte import NativeDecoder
from axiom_gtc.tile_prefill import Prefill, runtime
from axiom_gtc.tile_study import identity
from axiom_gtc.layout_prefill import LayoutPrefill, batch, OPTIONS, CONTROL, layout_runtime
from axiom_loop.investigation.layout_ranker import LayoutRanker
from scientia_x.prefix_schedule import schedule, check_minimum
from scientia_x.tile_search import balanced
from metrology.factorial_latency import design, evaluate, digest, ARMS

ROOT = Path(__file__).resolve().parents[1]/"docs"
FILES = ["discrimination", "indexed_planning", "interval_policy", "validated_routes",
         "byte_and_continuous", "scale_compression", "packed_decode_resolution"]
BUDGET = 12*1024*1024


def fingerprint(outputs):
    h = sha256()
    for y in outputs:
        h.update(len(y).to_bytes(4, "little"))
        h.update(y)
    return h.hexdigest()


def reference(d, prompts):
    rows = []
    for x in prompts:
        d.reset()
        rows.append(np.stack([d.step(v) for v in x]))
    d.reset()
    return fingerprint(rows)


def calibrate(d, bits, data):
    candidates = {}
    setup = []
    for option in OPTIONS:
        start = clock()
        s = LayoutPrefill(d, option, bits=bits, budget=BUDGET)
        setup.append(dict(option=option, extra=s.extra, setup_ns=clock()-start))
        candidates[option] = s
    rng = random.Random(19021+d._d+bits)
    records = []
    for n in (12, 24, 35, 48):
        route = balanced(n, 6)
        trials = []
        order = list(OPTIONS)
        for option in order:
            d.reset()
            candidates[option](data[:n], route)
        rng.shuffle(order)
        for j in range(len(order)):
            x = data[n*j:n*(j+1)]
            expected = reference(d, [x])
            samples = []
            for option in order[j:]+order[:j]:
                d.reset()
                start = clock()
                out = candidates[option](x, route)
                elapsed = clock()-start
                if fingerprint([out]) != expected:
                    raise ArithmeticError("calibration mismatch")
                samples.append([option, elapsed])
            trials.append(dict(input=sha256(x).hexdigest(), samples=samples))
        d.reset()
        records.append(dict(device=str(bits), shape=[d._d, n, bits], trials=trials))
    return records, setup


def profile(records):
    rows = []
    for record in records:
        table = {k: [] for k in OPTIONS}
        trials = record["trials"]
        if len(trials) != len(OPTIONS):
            raise ValueError("incomplete calibration")
        for t in trials:
            if len(t["samples"]) != len(OPTIONS) or {tuple(k) for k,_ in t["samples"]} != set(OPTIONS):
                raise ValueError("missing configuration")
            for k, elapsed in t["samples"]:
                if type(elapsed) is not int or elapsed < 1:
                    raise ValueError("invalid calibration")
                table[tuple(k)].append(elapsed)
        rows.append(dict(device=record["device"], shape=record["shape"],
                         times=[[key, median(vals)] for key, vals in table.items()]))
    return rows


def transfer(records):
    rows = profile(records)
    out = []
    targets = sorted({r["device"] for r in rows})
    for target in targets:
        model = LayoutRanker([r for r in rows if r["device"] != target], target)
        for r in rows:
            if r["device"] != target:
                continue
            options = [k for k in OPTIONS if k != CONTROL]
            # No target timings are passed to shortlist. Full enumeration lets
            # us score every uniform three-probe alternative on the same data.
            proposed = model.shortlist(r["shape"], options, 3)
            costs = dict(r["times"])
            pick = min(proposed, key=costs.get)
            random_cost = mean(min(costs[k] for k in subset) for subset in combinations(options, 3))
            best = min(costs[k] for k in options)
            out.append(dict(shape=r["shape"], proposed=proposed, pick=pick,
                            random_over_model=random_cost/costs[pick], regret=costs[pick]/best))
    return out


def batches(corpus, shared, forbidden):
    rng = random.Random(331+shared)
    fixtures = {}
    used = set()
    for _ in range(500):
        start = rng.randrange(0, len(corpus)-32)
        prefix = corpus[start:start+32] if shared else b""
        n = 48-len(prefix)
        offsets = rng.sample(range(len(corpus)-n), 4)
        prompts = [prefix+corpus[i:i+n] for i in offsets]
        if len(set(prompts)) != 4 or any(x in used or any(x in s for s in forbidden) for x in prompts):
            continue
        if not shared and len({x[0] for x in prompts}) != 4:
            continue
        used.update(prompts)
        fixtures[sha256(b"".join(prompts)).hexdigest()] = prompts
        if len(fixtures) == 24:
            return fixtures
    raise ValueError("insufficient batches")


def experiment(d, bits, option, fixtures, shared):
    control = Prefill(d, bits=bits, maximum=6)
    candidate = LayoutPrefill(d, option, bits=bits, budget=BUDGET)
    key = identity(control, 48)
    methods = dict(control=(control, False), layout=(candidate, False),
                   prefix=(control, True), both=(candidate, True))
    ids = {k:digest([key, s.binary, flag]) for k,(s,flag) in methods.items()}
    plan = design(list(fixtures), ids, 71+d._d+bits+shared)
    lock = digest(plan)
    for s, flag in methods.values():
        batch(s, [b"w"*48, b"w"*32+b"v"*16], share=flag)
    rows = []
    for idx, order in zip(plan["inputs"], plan["orders"]):
        prompts = fixtures[idx]
        expected = reference(d, prompts)
        lower = check_minimum(prompts, schedule(prompts))
        times, signatures = {}, {}
        for arm in order:
            s, flag = methods[arm]
            start = clock()
            out, count = batch(s, prompts, share=flag)
            times[arm] = clock()-start
            signatures[arm] = fingerprint(out)
            if signatures[arm] != expected or count != (lower if flag else 192):
                raise ArithmeticError("incorrect batch execution")
        rows.append(dict(input=idx, order=order, positions=lower, ns=times, output=signatures))
    result = evaluate(plan, lock, rows)
    print("study", d._d, bits, shared, option, result["eligible"],
          [round(v["speedup"],3) for v in result["stats"].values()], flush=True)
    return dict(key=key, option=option, shared=shared, extra=candidate.extra,
                candidate_binary=candidate.binary, plan=plan, lock=lock, rows=rows, result=result)


def run():
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[len(cpus)//2]})
    start = clock()
    if runtime()[0].prefill_caps() != 512:
        raise RuntimeError("paired vector-mode study requires both AVX2 and AVX-512")
    binary = layout_runtime()[1]
    build = clock()-start
    docs = [(ROOT/(name+".md")).read_bytes() for name in FILES]
    train = b"\n".join(docs[:3])
    corpus = b"\n".join(docs[4:])
    fixtures = {flag:batches(corpus, flag, [train, docs[3]]) for flag in (False, True)}
    records, setup, models = [], [], {}
    for w, layers, rate in ((64, 2, .002), (128, 3, .001), (256, 4, .0005)):
        weights, _ = pretrain(train, width=w, layers=layers, context=48, batch=4,
                              learning_rate=rate, steps=240, seed=816)
        d = models[w] = NativeDecoder(weights, packed=True, blocked=True, int8=True)
        for bits in (256, 512):
            data, overhead = calibrate(d, bits, docs[3])
            records.extend(data)
            setup.append(dict(width=w, bits=bits, retained_bytes=d.weight_bytes, layouts=overhead))
        print("calibrated", w, flush=True)
    recommendations = transfer(records)
    studies = []
    for row in recommendations:
        w, n, bits = row["shape"]
        if n == 48 and w != 128:
            for shared in (False, True):
                studies.append(experiment(models[w], bits, row["pick"], fixtures[shared], shared))
    return dict(seed=816, steps=240, build_ns=build, binary=binary, budget=BUDGET,
                documents={k:sha256(v).hexdigest() for k,v in zip(FILES,docs)},
                setup=setup, records=records, recommendations=recommendations, studies=studies)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), allow_nan=False, separators=(",", ":"))+"\n")
