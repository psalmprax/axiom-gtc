"""Optional exact, bounded terminal-continuation audit. Not a dispatch backend.

For the directed nonbacktracking matrix M, a partition induces an indicator
matrix P and integer quotient Q. Equal aggregated successor weights within
each class prove M P = P Q, including the terminal and uniform start vectors.
The equality survives the native per-coordinate upward division. This is a
finite certificate, not a proof of the complete corrected block transfer or
a physical logical-error reduction. The native incumbent is always default.
"""
from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from time import perf_counter

A = 10**40
S = 10**9
MAX_ARCS = 100_000
MAX_VERTICES = 100_000
MAX_TRANSITIONS = 2_000_000
MAX_REFINEMENT_VISITS = 8_000_000
MAX_STEPS = 512
MAX_REPLAY_WORK = 30_000_000
MAX_JSON = 64 * 1024 * 1024


class AuditRefusal(ValueError):
    """Malformed inputs or bounded audit outside supported resources."""


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def graph(n, edges, boundary):
    if type(n) is not int or not 1 <= n <= MAX_VERTICES:
        raise AuditRefusal("vertex count")
    if not isinstance(edges, (tuple, list)) or not 1 <= len(edges) <= MAX_ARCS // 2:
        raise AuditRefusal("edge count")
    if not isinstance(boundary, (tuple, list, set)) or not boundary:
        raise AuditRefusal("terminal vertex set")
    if any(type(x) is not int or not 0 <= x < n for x in boundary):
        raise AuditRefusal("terminal vertex domain")
    if len(set(boundary)) != len(boundary):
        raise AuditRefusal("duplicate terminal vertex")
    boundary = set(boundary)
    arcs = []
    outgoing = defaultdict(list)
    clean_edges = []
    for edge in edges:
        if not isinstance(edge, (tuple, list)) or len(edge) != 3:
            raise AuditRefusal("edge format")
        u, v, w = edge
        if any(type(x) is not int for x in (u, v, w)) or not (
            0 <= u < n and 0 <= v < n and u != v and 0 <= w < S
        ):
            raise AuditRefusal("edge domain")
        clean_edges.append((u, v, w))
        outgoing[u].append(len(arcs))
        arcs.append((u, v, w))
        outgoing[v].append(len(arcs))
        arcs.append((v, u, w))
    count = sum(len(outgoing[v]) - 1 for _, v, _ in arcs)
    if count > MAX_TRANSITIONS:
        raise AuditRefusal("transition cap")
    rows = [
        [(j, arcs[j][2]) for j in outgoing[v] if j != (i ^ 1)]
        for i, (_, v, _) in enumerate(arcs)
    ]
    marked = [int(v in boundary) for _, v, _ in arcs]
    return clean_edges, sorted(boundary), arcs, rows, marked, count


def _signature(row, labels):
    reduced = defaultdict(int)
    for j, w in row:
        if w:
            reduced[labels[j]] += w
    return tuple(sorted(reduced.items()))


def discover(rows, marked, count):
    """Deterministic refinement, retaining all previously distinguished classes."""
    labels = list(marked)
    visits = 0
    history = []
    while True:
        if visits + count + len(rows) > MAX_REFINEMENT_VISITS:
            raise AuditRefusal("refinement work cap")
        visits += count + len(rows)
        ids = {}
        new = []
        for i, row in enumerate(rows):
            key = (labels[i], _signature(row, labels))
            new.append(ids.setdefault(key, len(ids)))
        history.append(len(ids))
        if new == labels:
            return new, visits, history
        labels = new


def verify_partition(rows, marked, labels):
    """Reject malformed/stale witnesses; rederive all weighted quotient rows."""
    if not isinstance(labels, (tuple, list)) or len(labels) != len(rows):
        raise AuditRefusal("partition length")
    if any(type(c) is not int or not 0 <= c < len(rows) for c in labels):
        raise AuditRefusal("partition label domain")
    classes = len(set(labels))
    if set(labels) != set(range(classes)):
        raise AuditRefusal("partition labels not contiguous")
    seen = {}
    for i, row in enumerate(rows):
        pair = (_signature(row, labels), marked[i])
        c = labels[i]
        if c in seen and seen[c] != pair:
            raise AuditRefusal(f"partition intertwiner fails at arc {i}")
        seen[c] = pair
    return [seen[c][0] for c in range(classes)], [seen[c][1] for c in range(classes)]


def _step(rows, val):
    return [(sum(w * val[j] for j, w in row) + S - 1) // S for row in rows]


def _replay(arcs, rows, marked, labels, quotient, qmarked, steps, n):
    """Independently implement native vertex accumulation, checking all states."""
    totals = []
    for initial, qinitial, length in ((marked, qmarked, steps),
                                      ([1] * len(arcs), [1] * len(quotient), 16)):
        vals = [A * x for x in initial]
        qvals = [A * x for x in qinitial]
        acc = [0] * len(arcs)
        maxima = []
        for _ in range(length):
            weighted = [val * w for val, (_, _, w) in zip(vals, arcs)]
            sums = [0] * n
            for z, (u, _, _) in zip(weighted, arcs):
                sums[u] += z
            vals = [(sums[v] - weighted[i ^ 1] + S - 1) // S
                    for i, (_, v, _) in enumerate(arcs)]
            qvals = _step(quotient, qvals)
            if vals != [qvals[c] for c in labels]:
                raise AuditRefusal("independent state replay mismatch")
            maxima.append(max(vals))
            acc = [x + y for x, y in zip(acc, vals)]
        totals.append(([max(acc), max(vals)], maxima))
    return [totals[0][0], totals[1][1]]


def audit(n, edges, boundary, steps, partition=None, replay=False):
    """Return checked witness and operation-count routing recommendation.

    Cost gate deliberately compares setup and certificate arc/successor visits
    PLUS quotient weighted-product and row count to native's per-arc multiplications.
    This is a conservative proxy, not timing. No native dispatch is changed.
    """
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise AuditRefusal("step count")
    t0 = perf_counter()
    edges, boundary, arcs, rows, marked, count = graph(n, edges, boundary)
    if partition is None:
        labels, visits, history = discover(rows, marked, count)
    else:
        labels, visits, history = partition, 0, []
    quotient, qmarked = verify_partition(rows, marked, labels)
    labels = list(labels)
    native_products = len(arcs) * (steps + 16)
    qproducts = sum(map(len, quotient)) * (steps + 16)
    # Include arc/transition materialization + discovery + independent signature
    # verification and quotient row visits. No admission unless at least 10% cheaper.
    scan_cost = count + len(arcs)
    quotient_row_visits = len(quotient) * (steps + 16)
    proxy = 2 * scan_cost + visits + qproducts + quotient_row_visits
    eligible = 10 * proxy <= 9 * native_products
    cert = {
        "version": 1,
        "graph_sha256": digest([n, edges, boundary]),
        "constant_A": A,
        "denominator": S,
        "terminal_steps": steps,
        "norm_steps": 16,
        "partition": labels,
        "partition_origin": "discovered" if partition is None else "supplied",
        "quotient_rows": quotient,
        "terminal_class_indicator": qmarked,
        "arc_states": len(arcs),
        "classes": len(quotient),
        "intertwiner_verified": True,
        "native_weighted_products": native_products,
        "quotient_weighted_products": qproducts,
        "transition_count": count,
        "refinement_visits": visits,
        "certification_visits": scan_cost,
        "materialization_visits": scan_cost,
        "quotient_row_visits": quotient_row_visits,
        "refinement_class_history": history,
        "cost_proxy": proxy,
        "cost_gate_pass": eligible,
        "recommendation": "eligible_for_separate_benchmark" if eligible else "retain_native",
        "scope": "exact rounded terminal/backward norm only; native remains incumbent",
    }
    # Canonical certificate hash excludes nondeterministic timing and replay metadata.
    cert["certificate_sha256"] = digest(cert)
    cert["setup_seconds"] = perf_counter() - t0
    if replay:
        if (native_products + qproducts + quotient_row_visits
                + (len(arcs) + n) * (steps + 16) > MAX_REPLAY_WORK):
            raise AuditRefusal("replay work cap")
        t0 = perf_counter()
        cert["replayed_native_norm_values"] = _replay(arcs, rows, marked, labels, quotient, qmarked, steps, n)
        cert["replayed_arc_states"] = len(arcs) * (steps + 16)
        cert["replay_seconds"] = perf_counter() - t0
    return cert



def revalidate_certificate(n, edges, boundary, record, replay=False):
    """Recompute a stored deterministic witness against the supplied graph.

    Timings and optional native-executable results are observations, not part
    of the theorem/canonical digest. They are never trusted by this verifier.
    """
    if not isinstance(record, dict):
        raise AuditRefusal("certificate format")
    origin = record.get("partition_origin")
    if origin not in ("discovered", "supplied"):
        raise AuditRefusal("certificate partition origin")
    labels = record.get("partition")
    if not isinstance(labels, list):
        raise AuditRefusal("certificate partition format")
    fresh = audit(n, edges, boundary, record.get("terminal_steps"),
                  partition=labels if origin == "supplied" else None, replay=replay)
    observations = {"setup_seconds", "replay_seconds", "replayed_native_norm_values",
                    "replayed_arc_states", "native_executable_match", "native_seconds"}
    canonical = {k: v for k, v in fresh.items() if k not in observations}
    provided = {k: v for k, v in record.items() if k not in observations}
    if digest(canonical) != digest(provided):
        raise AuditRefusal("certificate graph or deterministic fields mismatch")
    return fresh


def run_native(executable, n, edges, boundary, steps):
    """Test adapter only; invoke unchanged native terminal_norm on validated input."""
    edges, boundary, *_ = graph(n, edges, boundary)
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise AuditRefusal("step count")
    with TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "graph.txt"
        fixture.write_text(f"{n} {len(edges)} {steps} {len(boundary)}\n"
                           + " ".join(map(str, boundary)) + "\n"
                           + "".join(f"{u} {v} {w}\n" for u, v, w in edges))
        t0 = perf_counter()
        proc = run([str(executable), str(fixture)], check=True, capture_output=True,
                   text=True, timeout=30)
        return [list(map(int, row.split())) for row in proc.stdout.splitlines()], perf_counter() - t0


def load_research_graph(path):
    if path.stat().st_size > MAX_JSON:
        raise AuditRefusal("graph file cap")
    raw = json.loads(path.read_text())
    rows = raw["graph"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ARCS // 2:
        raise AuditRefusal("research graph count")
    if any(not isinstance(row, list) or len(row) != 6 for row in rows):
        raise AuditRefusal("expected six-column research graph")
    return raw["vertices"], [(row[0], row[1], row[-1]) for row in rows], raw["boundary0"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="NEXUS-QEC sealed six-column graph JSON")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--native", type=Path, help="compare unchanged terminal_norm executable (implies replay)")
    args = parser.parse_args()
    try:
        n, edges, boundary = load_research_graph(args.graph)
        result = audit(n, edges, boundary, args.steps, replay=args.replay or args.native is not None)
        if args.native:
            values, elapsed = run_native(args.native, n, edges, boundary, args.steps)
            if values != result["replayed_native_norm_values"]:
                raise AuditRefusal("native executable disagrees")
            result["native_executable_match"] = True
            result["native_seconds"] = elapsed
        args.output.write_text(json.dumps(result, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"audit refused: {exc}\n")


if __name__ == "__main__":
    main()
