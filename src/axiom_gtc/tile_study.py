"""Optional four-checkout optimizer. No timing data can supply executable code."""
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import tempfile
from time import perf_counter_ns
import numpy as np
from axiom_loop.investigation.tile_policy import TilePolicy
from scientia_x.tile_search import balanced, programs
from metrology.paired_latency import ARMS, design, digest, decide


def identity(session, length):
    d = session.decoder
    info = Path("/proc/cpuinfo")
    model = platform.processor()
    if info.exists():
        model = next((v.split(":", 1)[1].strip() for v in info.read_text().splitlines()
                      if v.startswith("model name")), model)
    h = hashlib.sha256()
    for w in d._weights:
        h.update(w)
    return dict(schema=1, host=digest(platform.node()), cpu=model, system=platform.platform(),
                numpy=np.__version__, python=platform.python_version(), bits=session.bits,
                binary=session.binary, weights=h.hexdigest(), width=d._d, context=d._context,
                layers=d._layers, length=length, maximum=session.maximum, start=0)


def _path(directory, key):
    return Path(directory)/(digest(key)+".json")


def read_history(directory, key):
    path = _path(directory, key)
    if not path.exists():
        return []
    if path.stat().st_size > 4_000_000:
        raise ValueError("history too large")
    obj = json.loads(path.read_text())
    history = obj["history"]
    if (obj["key"] != key or obj["checksum"] != digest([key, history]) or
            not 1 <= len(history) <= 8):
        raise ValueError("inconsistent experiment history")
    seen = set()
    for item in history:
        verify(item, key)
        ids = set(item["plan"]["inputs"] + item["calibration_ids"])
        if seen.intersection(ids):
            raise ValueError("reused inputs in history")
        seen.update(ids)
    return history


def save(directory, key, history):
    path = _path(directory, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = dict(history=history, key=key, checksum=digest([key, history]))
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        try:
            json.dump(obj, f, allow_nan=False, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    try:
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def _ratio(record):
    return median(b/a for a, b in record["pairs"])


def verify(item, key):
    """Reconstruct the nomination, lock, validation verdict and runnable tiles."""
    n, maximum = key["length"], key["maximum"]
    policy = TilePolicy(n, maximum)
    calibration = item["calibration_ids"]
    probes = item["probes"]
    if (len(calibration) != 8 or len(set(calibration)) != 8 or
            set(calibration).intersection(item["plan"]["inputs"]) or
            not 2 <= len(probes) <= 32):
        raise ValueError("invalid calibration")
    fixed, base = balanced(n, 6), (1,)*n
    for p in probes:
        schedule = tuple(p["tiles"])
        if (schedule == base or schedule in policy.seen or len(p["pairs"]) != 8 or
                any(len(row) != 2 or any(type(t) is not int or not 1 <= t <= 10**15
                                        for t in row) for row in p["pairs"])):
            raise ValueError("invalid probe")
        policy.observe(schedule, _ratio(p))
    if tuple(probes[0]["tiles"]) != fixed:
        raise ValueError("missing fixed control")
    trial = tuple(min(probes[1:], key=_ratio)["tiles"])
    routes = dict(base=base, fixed=fixed, trial=trial)
    if item["plan"]["methods"] != [digest([key, routes[m]]) for m in ARMS]:
        raise ValueError("changed method")
    result = decide(item["plan"], item["commitment"], item["rows"])
    if result != item["result"]:
        raise ValueError("changed evaluation")
    return routes[result["winner"]]


def selection(history, key):
    """Require the same challenger to win two consecutive fresh validations."""
    n = key["length"]
    if not history:
        return (1,)*n
    current = verify(history[-1], key)
    result = history[-1]["result"]
    if result["winner"] != "trial":
        return current
    if (len(history) >= 2 and history[-2]["result"]["winner"] == "trial"
            and verify(history[-2], key) == current):
        return current
    return balanced(n, 6) if result["fixed"]["passed"] else (1,)*n


def _signature(logits, d):
    if not np.isfinite(d._kv).all():
        raise ArithmeticError("nonfinite cache")
    h = hashlib.sha256(logits)
    h.update(d._kv)
    return h.hexdigest()


def _reference(d, prompt):
    d.reset()
    d._kv.fill(0)
    logits = np.stack([d.step(x) for x in prompt])
    return _signature(logits, d)


def _time(session, x, route, target):
    d = session.decoder
    d.reset()
    d._kv.fill(0)
    start = perf_counter_ns()
    y = session(x, route)
    elapsed = perf_counter_ns()-start
    got = _signature(y, d)
    if got != target:
        raise ArithmeticError("logit or KV mismatch")
    return elapsed, got


def _study(session, calibration, validation, directory, budget, seed):
    data = list(calibration)+list(validation)
    if (len(calibration) != 8 or not 18 <= len(validation) <= 240 or len(validation)%6 or
            any(type(x) is not bytes for x in data) or len(set(data)) != len(data) or
            len(set(map(len, data))) != 1 or type(budget) is not int or not 2 <= budget <= 32
            or type(seed) is not int):
        raise ValueError("require 8 training and distinct blocks of 6 validation prompts")
    n = len(data[0])
    if not 8 <= n <= min(session.decoder._context, 256) or session.maximum < 6:
        raise ValueError("require length 8..256 and at least six positions of scratch")
    key = identity(session, n)
    history = read_history(directory, key)
    fixtures = {hashlib.sha256(x).hexdigest(): x for x in data}
    ids = list(fixtures)[:8]
    for prior in history:
        if set(fixtures).intersection(prior["plan"]["inputs"]+prior["calibration_ids"]):
            raise ValueError("fresh prompts required")
    base, fixed = (1,)*n, balanced(n, 6)
    policy = TilePolicy(n, session.maximum)
    for prior in history[-2:]:
        for obs in prior["probes"]:
            policy.observe(tuple(obs["tiles"]), _ratio(obs), prior=True)
    previous = verify(history[-1], key) if history else None
    references = {i: _reference(session.decoder, fixtures[i]) for i in ids}
    for b in range(1, session.maximum+1):
        _time(session, fixtures[ids[0]], balanced(n, b), references[ids[0]])
    policy.observe(base, 1.)
    probes = []
    start = perf_counter_ns()
    for step in range(budget):
        if not step:
            route = fixed
        elif step == 1 and previous and previous not in (base, fixed):
            route = previous
        else:
            candidates = {balanced(n, b) for b in range(2, session.maximum+1)}
            candidates.update(p for _, p in programs(n, policy.prices(), 24))
            route = policy.propose(sorted(candidates))
        if route is None:
            break
        pairs = []
        for j, i in enumerate(ids):
            order = (base, route) if (step+j)%2 == 0 else (route, base)
            times = {p: _time(session, fixtures[i], p, references[i])[0] for p in order}
            pairs.append([times[base], times[route]])
        record = dict(tiles=list(route), pairs=pairs)
        policy.observe(route, _ratio(record))
        probes.append(record)
    tuning_ns = perf_counter_ns()-start
    trial = tuple(min(probes[1:], key=_ratio)["tiles"])
    routes = dict(base=base, fixed=fixed, trial=trial)
    methods = [digest([key, routes[m]]) for m in ARMS]
    plan = design(list(fixtures)[8:], methods, seed)
    lock = digest(plan)
    rows = []
    for idx, order in zip(plan["inputs"], plan["orders"]):
        x = fixtures[idx]
        ref = _reference(session.decoder, x)
        times, signatures = {}, {}
        for m in order:
            times[m], signatures[m] = _time(session, x, routes[m], ref)
        rows.append(dict(input=idx, order=order, ns=times, output=signatures))
    item = dict(calibration_ids=ids, probes=probes, tuning_ns=tuning_ns,
                plan=plan, commitment=lock, rows=rows, result=decide(plan, lock, rows))
    updated = history[-7:]+[item]
    chosen = selection(updated, key)
    save(directory, key, updated)
    return dict(key=key, priors=len(history), probes=len(probes), tuning_ns=tuning_ns,
                proposed=trial, selected=chosen, **item["result"])


def study(session, calibration, validation, directory, *, budget=8, seed=314):
    """Use a fresh dedicated session and a single writer per workload."""
    if session.decoder._pos:
        raise ValueError("tune only on an empty session")
    try:
        return _study(session, tuple(calibration), tuple(validation), directory, budget, seed)
    finally:
        session.decoder.reset()
        session.decoder._kv.fill(0)


def dispatch(session, length, directory):
    """Freeze a decision for an exact hardware, model and length match.

    A prefix already in the cache or a different length uses the native control.
    Corrupt evidence raises before any decoder state changes.
    """
    if type(length) is not int or not 1 <= length <= session.decoder._context:
        raise ValueError("invalid dispatch length")
    key = identity(session, length)
    history = read_history(directory, key)
    route = selection(history, key)
    marker = _path(directory, key).with_suffix(".withdrawn")
    if marker.exists():
        stamp = marker.read_text()
        if len(stamp) != 64 or any(c not in "0123456789abcdef" for c in stamp):
            raise ValueError("invalid withdrawal")
        if stamp == digest(history):
            route = (1,)*length

    def run(x):
        if type(x) is not bytes or not 1 <= len(x) <= session.decoder._context-session.decoder._pos:
            raise ValueError("expected bytes")
        selected = route if len(x) == length and not session.decoder._pos else (1,)*len(x)
        return session(x, selected)
    return run


def audit(directory, row, *, withdraw=False):
    """Check independent paired observations for the active selection.

    Use trusted local measurements. A withdrawal applies only to this
    history. Newly constructed dispatchers see it until a new study replaces
    the history. Existing callables remain frozen.
    """
    key = row["key"]
    history = read_history(directory, key)
    if (not history or row["history_digest"] != digest(history) or
            tuple(row["selected"]) != selection(history, key)):
        raise ValueError("unknown or superseded selection")
    used = {x for r in history for x in r["calibration_ids"]+r["plan"]["inputs"]}
    pairs = row["pairs"]
    if (len(pairs) != 24 or len({p["input"] for p in pairs}) != 24 or
            any(p["input"] in used or type(p["first"]) is not int or p["first"] not in (0,1)
                or len(p["ns"]) != 2 or any(type(t) is not int or not 1 <= t <= 10**15
                                             for t in p["ns"])
                or len(p["output"]) != 2 or any(type(v) is not str or len(v) != 64 for v in p["output"])
                or p["output"][0] != p["output"][1] for p in pairs)
            or sum(p["first"] for p in pairs) != 12):
        raise ValueError("invalid post-selection record")
    a, b = zip(*(p["ns"] for p in pairs))
    speed = median(x/y for x, y in zip(a, b))
    wins = sum(x > y for x, y in zip(a, b))
    if row["speedup"] != speed or row["wins"] != wins:
        raise ValueError("invalid timing summary")
    tail = [sorted(v)[-2] for v in (a, b)]
    regressed = max(row["selected"]) > 1 and (speed <= 1 or tail[1] > tail[0])
    if regressed and withdraw:
        marker = _path(directory, key).with_suffix(".withdrawn")
        marker.write_text(digest(history))
    return dict(speedup=speed, wins=wins, p95_ns=tail, regressed=regressed)
