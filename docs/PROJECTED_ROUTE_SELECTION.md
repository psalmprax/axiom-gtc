# Choose a projection route from measured reuse

Use the opt-in policy when you already have comparable profiles for two or
more exact routes. Tie each profile to the same workload, hardware, software,
and exact-output contract. Do not mix CPU time and wall time. There is no
embedded benchmark atlas or automatic timing at dispatch.

```python
from axiom_gtc import ProjectionRouteProfile, select_projection_route

# scope is a caller-created lowercase SHA-256 for the shared measurement scope.
baseline = ProjectionRouteProfile("indexed", scope, "cpu", (90, 110), (18, 22))
packed = ProjectionRouteProfile("packed", scope, "cpu", (720, 810), (6, 8))
result = select_projection_route([baseline, packed], expected_calls=100,
                                 minimum_saving_bps=500)
assert result.route == "packed"
```

Using integer nanoseconds, the selector adds setup to the caller's expected
call count times the measured call range. It recommends a faster route only
when its highest modeled cost is strictly below every competing lowest cost
after the requested margin. If ranges overlap, keep the current route.
Optional ceilings exclude routes with missing or over-budget observed peak
RSS or measured resident plan bytes. A sole route admitted on bytes is not a
timing win. Admission does not enforce a runtime memory limit. Do not pass
packed index bytes as total retained plan memory. Observed timings are
not statistical confidence intervals or guarantees about future runs.

## Held-out coefficient-frame pilot

Nine new synthetic patterns span sparse and near-full selections, small
integers, rationals and signed-word overflow. The benchmark fixed the
families, random seed, four reuse counts (1, 8, 32, 96) and 5% separation
margin before measurement. On each pattern, six coefficient frames supplied
the range estimates; the other six measured the chosen route versus the
other exact paths. The original patterns and query coordinates are shared
between those frame sets: this is not evaluation on a new unseen pattern
without its own profile. Each timed result was checked against a separate
coordinate-wise oracle. The cached indexed reference is a benchmark arm,
not a new public indexed kernel or a proof of equivalent intermediate
limits for arbitrary inputs.

The policy kept indexed for 16 of 36 cases and abstained on 16. In the
benchmark, abstention used indexed. It picked the native packed plan in
four higher-reuse cases; it had the lowest held-out median CPU in all four.

| Pattern | Reuses | Indexed CPU ms | Selected CPU ms |
| --- | ---: | ---: | ---: |
| 60 × 48 × 60, 1100 requests | 32 | 35.50 | 12.12 |
| 60 × 48 × 60, 1100 requests | 96 | 105.15 | 22.16 |
| 28 × 48 × 28, 650 requests | 32 | 35.87 | 11.07 |
| 28 × 48 × 28, 650 requests | 96 | 110.49 | 19.04 |

The opted-in path spent 66–83% less CPU in the four winning cells, including
setup and result allocation but excluding profiling. Calibration's timed
work alone cost about 505 and 577 ms on the two winning patterns. At 96 calls,
it would take at least seven equivalent batches to recoup that calibration,
before accounting for other calibration overhead. Do not re-profile short-
lived workloads. The policy also missed a meaningful win: in one abstained
96-call case the indexed fallback spent 1.93× the best measured CPU. This is
a conservative local aid, not production auto-dispatch. No deployment, disk,
energy, monetary savings, or new peak-RSS gain was measured by this run.

[Raw calibration and held-out timings](projected-route-selection.jsonl).

```bash
PYTHONPATH=src python benchmarks/projected_route_selection.py \
  --native build/native/libaxiom_gtc_native.so
```
