"""Matched one-to-four T12 capacity benchmark using actual unchanged native decoders."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from axiom_gtc.css_code_sector import parity, rank
from axiom_gtc.direct_sum_css import DirectSumCSSCode, DirectSumCSSSector
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_parity_ml import NativeParityMLDecoder
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.parity_twelve_css64 import TWELVE_TARGET_MASK, parity_twelve_css64

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "506dc2f3d60a0d45239c085bbf1451cd0a20faa7"
SEED = 261252
QUERY_COUNT = 512
TRIALS = 5
ROUNDS = 23
CNOT = np.eye(4)
CNOT[:, [1, 3]] = CNOT[:, [3, 1]]
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ry(a):
    return np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])


def phase(a):
    return np.diag([1, np.exp(1j * a)])


def weight_mask(rng, n, w):
    return sum(1 << int(i) for i in rng.choice(n, w, replace=False))


def interval(low, high):
    return {"exact_lower": str(low), "exact_upper": str(high), "lower": float(low), "upper": float(high)}


def compose(low, high, blocks):
    require(0 <= low <= high <= 1 and 1 <= blocks <= 4, "invalid block interval")
    return interval(1 - (1 - low) ** blocks, 1 - (1 - high) ** blocks)


def dense_gate(v, u, sites):
    """Independent bit-index gather/scatter reference, no tensor merge implementation."""
    mask = sum(1 << q for q in sites)
    idx = np.arange(len(v), dtype=np.intp)
    base = idx[(idx & mask) == 0]
    inds = np.array([base | sum(((i >> j) & 1) << q for j, q in enumerate(sites)) for i in range(len(u))])
    out = v.copy()
    out[inds] = u @ v[inds]
    return out


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return time.perf_counter() - start, result


def alternating(first, second, trials=TRIALS):
    timings = [[], []]
    outputs = [None, None]
    for i in range(trials):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            elapsed, value = timed((first, second)[j])
            timings[j].append(elapsed)
            outputs[j] = value
    return timings, outputs


def mask_panel(rng):
    # All four modules receive the same predeclared number of data-fault rounds;
    # every prefix of modules uses identical faults in the scaling comparison.
    return [[(weight_mask(rng, 64, 3), weight_mask(rng, 64, 3)) for _ in range(4)] for _ in range(ROUNDS)]


def structure(code, blocks):
    n, k = code.n, code.k
    require((n, k) == (64 * blocks, 12 * blocks), "dimension mismatch")
    require(rank(code.sx) == 19 * blocks and rank(code.sz) == 33 * blocks, "stabilizer rank mismatch")
    require(not any(parity(x, z) for x in code.sx for z in (*code.sz, *code.lz)), "X-check commutation")
    require(not any(parity(x, z) for x in code.lx for z in code.sz), "Z-check commutation")
    require(all(parity(x, z) == (i == j) for i, x in enumerate(code.lx) for j, z in enumerate(code.lz)),
            "logical witness pairing")
    require(code.basis_support == 1 << (19 * blocks), "branch support count")
    return {"data_qubits": n, "logical_qubits": k, "blocks": blocks, "code_rate": k / n,
            "x_rank": 19 * blocks, "z_rank": 33 * blocks, "basis_support": str(code.basis_support),
            "exact_masks": {key: [str(x) for x in getattr(code, key)] for key in ("sx", "sz", "lx", "lz")}}


def query_words(rng, k):
    return [int(v) for v in rng.integers(0, 1 << k, size=QUERY_COUNT, dtype=np.uint64)]


def product_workload(code, angles, phases, queries):
    def make():
        q = DirectSumCSSSector(code)
        for i in range(code.k):
            q.logical(ry(angles[i]), (i,))
            q.logical(phase(phases[i]), (i,))
        actual = np.array([q.logical_amplitude(w) for w in queries])
        return q, actual
    elapsed = []
    for _ in range(TRIALS):
        t, (q, actual) = timed(make)
        elapsed.append(t)
    expected = np.array([np.prod([np.sin(angles[i] / 2) * np.exp(1j * phases[i]) if w >> i & 1
                                  else np.cos(angles[i] / 2) for i in range(code.k)]) for w in queries])
    error = float(np.max(abs(actual - expected)))
    require(error < 1e-14 and len(q.factors) == code.k, "active product mismatch")
    return {"all_logical_sites_active": code.k, "factor_count": len(q.factors),
            "logical_coefficient_bytes": q.logical_state_bytes, "physical_support": str(q.support),
            "dense_full_logical_complex128_bytes_not_allocated": 16 * (1 << code.k),
            "query_count": len(queries), "max_logical_amplitude_error": error,
            "gate_and_query_seconds": elapsed, "median_seconds": statistics.median(elapsed)}


def full_factor_workload(c, code, decoder, states, plans, errors, queries):
    blocks = len(code.blocks)
    groups = tuple(tuple(range(12 * i, 12 * (i + 1))) for i in range(blocks))

    def direct():
        state = DirectSumCSSSector(code, groups, states[:blocks])
        for (u, sites), faults in zip(plans, errors, strict=True):
            for block in range(blocks):
                state.logical(u, tuple(q + 12 * block for q in sites))
            state.pauli(code.join(tuple(x for x, _ in faults[:blocks])),
                        code.join(tuple(z for _, z in faults[:blocks])))
            require(state.correct((decoder,) * blocks) is not None, "native direct-sum correction abstained")
        return state

    def separate():
        out = []
        for block in range(blocks):
            state = MultiCSSSector(c, states[block])
            for (u, sites), faults in zip(plans, errors, strict=True):
                state.logical(u, sites)
                state.pauli(*faults[block])
                require(decoder.correct(state) is not None, "native independent correction abstained")
            out.append(state)
        return out

    ts, (actual, independent) = alternating(direct, separate)
    logical = np.array([actual.logical_amplitude(w) for w in queries])
    expected = np.array([np.prod([state.state[(w >> (12 * j)) & 4095]
                                  for j, state in enumerate(independent)]) for w in queries])
    err = float(np.max(abs(logical - expected)))
    require(err < 1e-14, "direct logical amplitudes differ")
    ph_err = 0.0
    ph_rel = 0.0
    for w in queries:
        m = 0
        for i, l in enumerate(code.lx):
            if w >> i & 1:
                m ^= l
        a = actual.amplitude(m)
        b = np.prod([state.amplitude((m >> (64 * j)) & ((1 << 64) - 1))
                     for j, state in enumerate(independent)])
        ph_err = max(ph_err, float(abs(a - b)))
        ph_rel = max(ph_rel, float(abs(a - b) / max(abs(b), 1e-300)))
    require(ph_err < 1e-20 and ph_rel < 1e-10, "direct physical amplitudes differ")
    require(actual.logical_state_bytes == sum(s.state.nbytes for s in independent), "payload mismatch")
    refusal = {"full_logical_expansion": False, "merge_two_full_blocks": False}
    if blocks > 1:
        before = tuple((sites, vec.copy()) for sites, vec in actual.factors)
        try:
            actual.logical(CNOT, (0, 12))
        except ValueError:
            refusal["merge_two_full_blocks"] = True
        require(refusal["merge_two_full_blocks"], "unbounded entanglement admitted")
        require(all(a[0] == b[0] and np.array_equal(a[1], b[1])
                    for a, b in zip(before, actual.factors, strict=True)), "refusal mutated factor state")
        try:
            actual.logical_state()
        except ValueError:
            refusal["full_logical_expansion"] = True
        require(refusal["full_logical_expansion"], "full dense state budget violated")
    return {"logical_sites": code.k, "arbitrary_full_factors": [12] * blocks,
            "logical_coefficient_bytes": actual.logical_state_bytes,
            "dense_full_logical_complex128_bytes_not_allocated": 16 * (1 << code.k),
            "local_gates_per_block": len(plans), "native_recovery_rounds": len(errors),
            "constituent_native_recovery_requests": len(errors) * blocks,
            "exact_logical_and_physical_queries": len(queries),
            "max_logical_amplitude_error": err, "max_physical_amplitude_error": ph_err,
            "max_physical_relative_error": ph_rel, "physical_support": str(actual.support),
            "direct_seconds": ts[0], "separate_seconds": ts[1],
            "median_direct_seconds": statistics.median(ts[0]),
            "median_separate_seconds": statistics.median(ts[1]),
            "direct_over_separate_median": statistics.median(ts[0]) / statistics.median(ts[1]),
            "budget_refusal_controls": refusal}


def active_groups(blocks):
    require(2 <= blocks <= 4, "need multiple blocks")
    base, extra = divmod(16, blocks)
    return tuple(tuple(range(12 * i, 12 * i + base + (i < extra))) for i in range(blocks))


def entangled_workload(code, decoder, rng):
    blocks = len(code.blocks)
    groups = active_groups(blocks)
    sites = sum(groups, ())
    gates = [(ry(float(rng.uniform(-1.5, 1.5))), (q,)) for q in sites]
    gates += [(CNOT, (sites[i], sites[(i + 1) % 16])) for i in range(16)]
    gates += [(phase(.73), (sites[4],)), (CNOT, (sites[3], sites[12]))]
    initial = np.zeros(1 << 16, complex)
    initial[0] = 1

    def direct():
        q = DirectSumCSSSector(code, groups)
        for u, ss in gates:
            q.logical(u, ss)
        return q

    def dense():
        a = initial
        for u, ss in gates:
            a = dense_gate(a, u, tuple(sites.index(i) for i in ss))
        return a

    ts, (q, independent) = alternating(direct, dense)
    require(len(q.factors) == 1 and q.factors[0][0] == sites, "entangled factor wrong support")
    error = float(np.max(abs(q.factors[0][1] - independent)))
    require(error < 1e-14, "entangled dense mismatch")
    # Independent Schmidt singular values across each module versus all others.
    second = []
    for group in groups:
        rows = [15 - sites.index(q) for q in group]
        cols = [i for i in range(16) if i not in rows]
        mat = independent.reshape((2,) * 16).transpose(rows + cols).reshape(1 << len(rows), -1)
        second.append(float(np.linalg.svd(mat, compute_uv=False)[1]))
    require(all(v > 1e-8 for v in second), "not entangled across every module cut")
    for _ in range(16):
        fault = [(weight_mask(rng, 64, 3), weight_mask(rng, 64, 3)) for _ in range(blocks)]
        q.pauli(code.join(tuple(x for x, _ in fault)), code.join(tuple(z for _, z in fault)))
        require(q.correct((decoder,) * blocks) is not None, "entangled native recovery abstention")
    fidelity = float(abs(np.vdot(independent, q.factors[0][1])) ** 2)
    require(abs(fidelity - 1) < 1e-12, "entangled recovery fidelity")
    # The last module's undetectable logical witness cannot be erased.
    q.pauli(code.lx[12 * (blocks - 1)], 0)
    require(q.syndrome() == ((0, 0),) * blocks, "logical witness syndrome")
    q.canonicalize()
    wrong = float(abs(np.vdot(independent, q.factors[0][1])) ** 2)
    require(wrong < .999, "logical witness was erased")
    # An additional site would require >16 entangled active bits; refuse before mutation.
    other = next(i for i in range(code.k) if i not in sites)
    before = q.factors[0][1].copy()
    try:
        q.logical(CNOT, (sites[0], other))
    except ValueError:
        require(np.array_equal(before, q.factors[0][1]) and len(q.factors) == 1,
                "17-site refusal mutated state")
    else:
        raise ValueError("17-site gate admitted")
    return {"active_logical_sites": 16, "allocated_data": code.n, "active_groups": [list(g) for g in groups],
            "second_schmidt_coefficient_each_module_cut": second, "gates": len(gates),
            "logical_coefficient_bytes": q.logical_state_bytes,
            "max_dense_16_reference_state_error": error, "native_recovery_rounds": 16,
            "constituent_native_recovery_requests": 16 * blocks,
            "decoded_fidelity": fidelity, "undetected_logical_fidelity": wrong,
            "direct_gate_seconds": ts[0], "dense_16_gate_seconds": ts[1],
            "median_direct_gate_seconds": statistics.median(ts[0]),
            "median_dense_16_gate_seconds": statistics.median(ts[1]),
            "17_site_gate_refused_atomically": True,
            "scope": "exact one 16-active factor spanning all modules; other logical bits fixed, no arbitrary full entanglement"}


def iid_panel(c, decoder, rng, blocks, n=4096):
    failures = 0
    admitted = 0
    logical_failures = 0
    for _ in range(n):
        bad = False
        for _ in range(blocks):
            x = sum(1 << int(i) for i in np.flatnonzero(rng.random(64) < .001))
            z = sum(1 << int(i) for i in np.flatnonzero(rng.random(64) < .0001))
            rep = decoder.representative(c.syndrome(x, z))
            failed = rep is None
            if rep is not None:
                admitted += 1
                require(c.syndrome(x ^ rep[0], z ^ rep[1]) == (0, 0), "IID representative invalid")
                failed = c.logical_masks(x ^ rep[0], z ^ rep[1]) != (0, 0)
            logical_failures += int(failed)
            bad |= failed
        failures += int(bad)
    return {"joint_trials": n, "constituent_requests": n * blocks, "admitted": admitted,
            "failed_blocks_including_abstention": logical_failures, "joint_any_block_failure": failures,
            "scope": "finite IID plumbing panel, not evidence for the certified rare probabilities"}


def run():
    cert = ROOT / "benchmarks/data/qec64-parity-next1112.json"
    baseline = ROOT / "benchmarks/direct-sum-css-receipt.json"
    r = json.loads(cert.read_text())
    c = parity_twelve_css64()
    for name in ("sx", "sz", "lx", "lz"):
        require(tuple(map(int, r[name])) == getattr(c, name), "T12 certificate mismatch")
    low, high = Fraction(r["selected"]["exact_lower"]), Fraction(r["selected"]["exact_upper"])
    prior = json.loads(baseline.read_text())["noise_bounds"]["two_blocks_any_failure"]
    require(compose(low, high, 2) == prior, "prior frozen 128/24 interval mismatch")
    rng = np.random.default_rng(SEED)
    states = [rng.normal(size=4096) + 1j * rng.normal(size=4096) for _ in range(4)]
    states = [v / np.linalg.norm(v) for v in states]
    angles, phases = rng.uniform(-2, 2, 48), rng.uniform(-2, 2, 48)
    plans = [(ry(float(rng.uniform(-2, 2))), (i,)) for i in range(12)]
    plans += [(CNOT, (i, i + 1)) for i in range(11)]
    errors = mask_panel(rng)
    output = {"source_head": SOURCE, "seed": SEED, "source_certificate_sha256": sha(cert),
              "existing_128_receipt_sha256": sha(baseline),
              "source_APEDP_head": r["source_APEDP_head"],
              "source_sha256": {name: sha(ROOT / name) for name in (
                  "src/axiom_gtc/direct_sum_css.py", "src/axiom_gtc/parity_twelve_css64.py",
                  "src/axiom_gtc/native_fused_x7.py", "src/axiom_gtc/native_zml32.py",
                  "native/bchx7/bin/linux-x86_64/libbchx7.so", "native/zml32/bin/linux-x86_64/libzml32.so")},
              "noise_model": "IID independent X=.001 Z=.0001 per physical data coordinate, ideal syndrome, any block fails (including abstention); exact monotone independent-block composition, no per-logical/hardware estimate",
              "trials_per_timing": TRIALS, "rows": []}
    with NativeFusedPhysicalX7(c, TWELVE_TARGET_MASK) as nx, NativePackedZML(c) as nz:
        decoder = NativeParityMLDecoder(nx, nz)
        require(nz.failure_units == int(r["selected"]["z_units"]), "native Z ML certificate units")
        output["shared_native_decoder_context_bytes"] = {"x": nx.context_bytes, "z": nz.context_bytes}
        for blocks in range(1, 5):
            code = DirectSumCSSCode((c,) * blocks)
            q = query_words(np.random.default_rng(SEED + blocks), code.k)
            row = {"geometry": structure(code, blocks), "exact_any_block_failure": compose(low, high, blocks),
                   "product": product_workload(code, angles, phases, q),
                   "full_12_factors": full_factor_workload(c, code, decoder, states, plans, errors, q),
                   "iid_panel": iid_panel(c, decoder, np.random.default_rng(SEED + 100 + blocks), blocks)}
            if blocks > 1:
                row["entangled_16"] = entangled_workload(code, decoder, np.random.default_rng(SEED + 200))
            output["rows"].append(row)
            print(f"{code.n}/{code.k}: factors={row['full_12_factors']['logical_coefficient_bytes']} B "
                  f"direct {row['full_12_factors']['median_direct_seconds']*1000:.3f} ms "
                  f"separate {row['full_12_factors']['median_separate_seconds']*1000:.3f} ms", flush=True)
    try:
        DirectSumCSSCode((c,) * 5)
    except ValueError:
        output["five_block_budget_refused"] = True
    else:
        raise ValueError("five-block allocation admitted")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(), indent=2) + "\n")
