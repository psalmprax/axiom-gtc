"""Independent native comparison, adversarial partition controls, and cost gate."""
from pathlib import Path
import json
import random
import sys
import partition_audit as p


def refusal(call, expected):
    try:
        call()
    except p.AuditRefusal as exc:
        assert expected in str(exc), (str(exc), expected)
    else:
        raise AssertionError(f"accepted invalid {expected}")


def check(n, edges, boundary, steps, native):
    c = p.audit(n, edges, boundary, steps, replay=True)
    values, _ = p.run_native(native, n, edges, boundary, steps)
    assert c["replayed_native_norm_values"] == values
    assert c["replayed_arc_states"] == 2 * len(edges) * (steps + 16)
    assert c["intertwiner_verified"] is True
    assert c["cost_gate_pass"] == (10 * c["cost_proxy"] <= 9 * c["native_weighted_products"])
    assert c["recommendation"] == (
        "eligible_for_separate_benchmark" if c["cost_gate_pass"] else "retain_native"
    )
    assert p.audit(n, edges, boundary, steps)["certificate_sha256"] == c["certificate_sha256"]
    stored = json.loads(json.dumps(c))
    assert p.revalidate_certificate(n, edges, boundary, stored)["certificate_sha256"] == c["certificate_sha256"]
    stored["cost_gate_pass"] = not stored["cost_gate_pass"]
    refusal(lambda: p.revalidate_certificate(n, edges, boundary, stored), "deterministic fields")
    return c


def main(native):
    nx, ny = 20, 7

    def v(x, y):
        return (x % nx) * ny + (y % ny)

    n = nx * ny
    edges = [(v(x, y), v(x + 1, y), 150_000_001)
             for x in range(nx) for y in range(ny)]
    edges += [(v(x, y), v(x, y + 1), 250_000_003)
              for x in range(nx) for y in range(ny)]
    terminals = [v(x, 0) for x in range(nx)]
    c = check(n, edges, terminals, 48, native)
    assert c["classes"] < c["arc_states"] // 5
    assert c["cost_gate_pass"]
    labels = c["partition"]
    assert p.audit(n, edges, terminals, 48, partition=labels)["intertwiner_verified"]
    altered = list(edges)
    u, vv, w = altered[0]
    altered[0] = (u, vv, w + 1)
    refusal(lambda: p.audit(n, altered, terminals, 48, partition=labels), "intertwiner")
    refusal(lambda: p.audit(n, edges, terminals[:-1], 48, partition=labels), "intertwiner")
    for bad in (labels[:-1], labels + [0]):
        refusal(lambda: p.audit(n, edges, terminals, 48, partition=bad), "length")
    for x in (-1, True, 0.0, len(labels)):
        bad = labels.copy()
        bad[0] = x
        refusal(lambda: p.audit(n, edges, terminals, 48, partition=bad), "domain")
    bad = [i + 1 for i in labels]
    refusal(lambda: p.audit(n, edges, terminals, 48, partition=bad), "contiguous")
    for edge in ((0, 0, 1), (0, n, 1), (True, 1, 1),
                 (0, 1, 1.0), (0, 1, -1), (0, 1, p.S)):
        refusal(lambda: p.audit(n, [edge], terminals, 16), "edge domain")
    for boundary in ([], [0, 0], [True], [n], [0.0]):
        refusal(lambda: p.audit(n, edges, boundary, 16), "terminal vertex")
    for steps in (True, 0, p.MAX_STEPS + 1):
        refusal(lambda: p.audit(n, edges, terminals, steps), "step count")
    check(5, [(0, 1, 0), (0, 1, 1), (1, 2, 1234), (3, 4, 521)], [2], 8, native)
    check(3, [(0, 1, 1), (1, 2, 2)], [0, 1, 2], 4, native)
    rng = random.Random(20270101)
    es = [(i, i + 1, rng.randrange(1, p.S // 3)) for i in range(10)]
    es.extend([(0, 5, 333), (2, 7, 91), (3, 10, 741)])
    d = check(11, es, [0, 10], 8, native)
    assert not d["cost_gate_pass"]
    for field, cap, expectation in (
        ("MAX_TRANSITIONS", 1, "transition cap"),
        ("MAX_REFINEMENT_VISITS", 1, "refinement work cap"),
        ("MAX_REPLAY_WORK", 1, "replay work cap"),
    ):
        old = getattr(p, field)
        setattr(p, field, cap)
        try:
            refusal(lambda: p.audit(n, edges, terminals, 48, replay=True), expectation)
        finally:
            setattr(p, field, old)
    refusal(lambda: p.audit(p.MAX_VERTICES, [(0, 1, 1)], [1], p.MAX_STEPS, replay=True),
            "replay work cap")
    print("Partition audit: exact native replay, mutation/refusal controls, caps, cost gate PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
