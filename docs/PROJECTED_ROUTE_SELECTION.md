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

## Lower-cost calibration experiment

A second frozen synthetic set used different shapes and seed 80341369.
The lighter procedure uses two trials, three calibration frames and three
calls per frame, versus five trials, six frames and eight calls. Both
procedures were compared with the same six held-out coefficient frames
per pattern. This is a timing study, not a change to the default or to
the selection rule.

Calibration used **85% less CPU at the median** across nine patterns
(range 57–91%). The lighter procedure caught five of the seven packed
wins identified by full calibration. With the indexed fallback, it
never selected a slower execution route in the 36 measured cells,
but missed a useful medium-size pattern at 32 and 96 reuses.
Profiling cost still changed the decision economics: after adding the
entire light profiling run (including checks), only two of the five
native recommendations beat indexed execution without profiling.

| Pattern at 96 calls | Indexed CPU ms | Native CPU ms | Light calibration CPU ms | Net CPU reduction |
| --- | ---: | ---: | ---: | ---: |
| 56 × 48 × 56, 1600 requests | 187.67 | 29.14 | 105.69 | 28% |
| 42 × 48 × 42, 1000 requests | 162.28 | 30.54 | 110.65 | 13% |

Observed end-to-end net savings and calibration effectiveness are specific
to these fixtures and this machine. Reusable scopes on representative
workloads are still needed before promoting a calibration strategy.
[Raw calibration and held-out timings](projected-calibration-cost.jsonl).

```bash
PYTHONPATH=src python benchmarks/projected_calibration_cost.py \
  --native build/native/libaxiom_gtc_native.so
```

## Reuse measurements in another process

`coordinate_projection_profile_scope` hashes canonical shapes, stored
coordinates, contracted-axis pairing, and sorted requested outputs. It
does **not** hash operand coefficients. Supply three lowercase SHA-256
digests: the route implementations, the measured machine/runtime, and
the assumptions (coefficient distribution/range, exact result contract,
resource budgets and profiling policy). Regenerate a profile when any
of these change. The helper does not attest those digests or detect
performance drift on an unchanged machine.

```python
from axiom_gtc import (
    coordinate_projection_profile_scope, decode_projection_profiles,
    encode_projection_profiles, select_projection_route,
)

scope = coordinate_projection_profile_scope(
    left, right, (1,), (0,), requested,
    implementation_sha256=build_identity,
    environment_sha256=machine_and_runtime_identity,
    assumptions_sha256=arithmetic_and_profiling_policy_identity,
)
# Each measured ProjectionRouteProfile for these same conditions uses 'scope'.
data = encode_projection_profiles(measured)
# Store data in an application-controlled location and load it as bytes later.
profiles = decode_projection_profiles(data, expected_scope=scope, expected_clock="cpu")
result = select_projection_route(profiles, expected_calls=96, minimum_saving_bps=500)
```

Bundles are deterministic JSON, limited to 16 KiB and at most eight
routes. Decode fails closed on changed scope/clock, schema or invalid
intervals. Scope equality is not authentication; do not adopt untrusted
timings. No ambient file access, hidden profiling, runtime admission
change or enabled-by-default path. An application can remeasure or
continue using its current exact path if stored evidence no longer fits.

### Cross-process pilot

Three fresh calibration/replay process pairs used the nine fixed selector
patterns. All 27 bundles reproduced the stored scope and SHA-256 and
all 108 choices across the four reuse counts. Bundles were 467–496 bytes.
Elapsed process CPU measured here includes identity construction and
selection; fresh also includes calibration and exact calibration checks.
Replay includes reading and validating the stored file. Initial artifact
write, process startup, environment fingerprint acquisition, and executing
the final job are excluded.

| Workload | Fresh CPU ms | Reused CPU ms |
| --- | ---: | ---: |
| 60 × 48 × 60, 1100 requests | 98.34 | 2.49 |
| 28 × 48 × 28, 650 requests | 87.34 | 1.56 |
| Tiny two-request case | 0.47 | 0.16 |

Replay reduced **profiling-and-selection CPU** by a median **17.5×**
across these nine cases (range 2.9–98.1×, medians of process timings).
It does not accelerate the dot/contraction itself or guarantee the
saved decision is still fastest in a changed workload. The largest
residual replay cost is constructing and hashing the input identities.
[Raw paired evidence](projected-profile-bundle.jsonl).

```bash
PYTHONPATH=src python benchmarks/projected_profile_bundle.py --mode calibrate --directory /tmp/gtc-profiles
PYTHONPATH=src python benchmarks/projected_profile_bundle.py --mode reuse --directory /tmp/gtc-profiles
```

## If two fast routes overlap

Without extra arguments, the selector still requires a strict modeled
winner over every admitted route. Pass `default_route="indexed"` only
when that is your currently profiled route. If there is no clear winner,
an alternative can be recommended with reason
`strict_saving_vs_default` when its highest modeled cost still clears
the saving margin against the default's lowest. Among such alternatives
the selector uses the lowest upper cost. It does not claim that choice
is the fastest. A default rejected by byte screening cannot be used
as a timing comparison. The API does not switch routes automatically.

## Public sparsity benchmark

The [public Matrix Market result](PROJECTED_MATRIX_MARKET.md) checks
this strategy against a cached indexed baseline, both AXIOM prepared
routes, and a native SciPy baseline where checked-sized integers permit
an exact comparison.
