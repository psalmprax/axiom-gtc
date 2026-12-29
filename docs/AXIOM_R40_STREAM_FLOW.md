# R40: Strict-budget streamed coherent observable contraction

R39 is unchanged and remains the baseline. R40 is an explicit opt-in
observable engine, not a full-state simulator, physical quantum speedup,
or an unrestricted 128-qubit simulation. The goal is to make the memory
tradeoff an enforceable contract rather than a retrospective peak count.

## Proof-preserving mechanism

R39 encodes exact complex Pauli histories as a constrained graph with
query-specific affine offsets. R40 preserves this graph, every real and
complex phase, and the exact query partition. It changes how factors are
evaluated and held in memory.

1. **Symbolic initial tensors.** A rotation, parity equation, phase or
   constant is evaluated directly from its affine literal and the
   assignment in a bucket. No original coefficient table is materialized.
2. **Streamed bucket evaluation.** For each output assignment and exact
   query equivalence class, multiply factor values for the eliminated
   variable's two values and sum them. Allocate only the resulting output
   tensor; the full union product is never allocated. Consume and release
   every input intermediate after the bucket. Query equivalence comes
   from the ordered tuple of input partition classes, never from matching
   approximate numerical answers.
3. **Independent resident audit.** Replay all bucket memberships,
   separators, query-class signatures, and intermediate lifetimes. Before
   a numeric allocation, check actual resident entries plus fresh output,
   reserved batch readouts and 16 conservative scalar-register entries
   against the declared cap. The audit and runtime peak must agree.
4. **Exact streamed query chunks and slices.** If the full query class
   batch exceeds the cap, choose a smaller partition chunk under the
   same symbolic chart and separator plan. If necessary, slice up to six
   history variables, preflight aggregate work, and sum **all** assignments
   with a balanced bounded accumulator. Each slice must reproduce the
   query-class partition. No stochastic approximation or postselection.
5. **In-place shared affine state.** If a bounded complementary state
   chart fits, update XOR-paired amplitudes in place: save the two old
   amplitudes in scalar registers and apply the same explicit certified
   multiply/add formula. No additional full-state scratch arrays.
   Observable correlations stream a scalar sum. The R38 l2 error ledger
   remains applicable because the numerical operations are unchanged.

The native C implementation uses binary64, gradual underflow, explicit
operation ordering, no FMA contraction and no fast math. It rejects
unsupported floating-point rounding/environment flags. The complex L1
error disks include product, addition and subnormal error. The portable
scalar implementation uses the same formula and is verified independently.
The native kernel uses no dynamic allocation: the caller allocates each
preflighted output. The source and Linux x86_64 binary are committed;
native binary SHA-256
`5a0074cd1aee37705abb1fca17c041658ed2bc460daa02ef0d81703f9486f10a`.

**Logical resident accounting:** one intermediate factor entry is the
complex center and error radius (three binary64 scalars); an in-place
affine state entry is a complex coefficient (two scalars). The cap includes
retained intermediate coefficient entries, new output, reserved batch
readouts and bounded scalar registers. Symbolic recipe metadata, masks,
indices, Python objects and process RSS are separate. Reported RSS is
measured process maximum (KiB). This is not a hard physical-byte limit.
R38's reported factor peak excluded the temporary union product, R39
included the class-expanded product but its affine route counted only
state coefficients. Thus equal configured caps are a useful operational
comparison but **not identical historical allocation ledgers**.

## Equal-configured-cap evaluation

All 42 original R39 cases (540 readouts) were replayed at three fixed caps,
with a per-query allowance of 12M work units and max output table <=65,536
(or lower configured cap). Routes run in cold single-threaded CPU
subprocesses; 20-second subprocess timeouts are retained separately.
Independent reference timing context uses existing Aer/tree/gate tensor
receipts; these external simulators do not expose the same logical-entry
cap. Fresh direct gate reference retries have 60-second timeout, explicitly
separate from original 25-second timeout.

| Frozen 42 cases | R38 observed | R39 observed | R40 observed | R40 complete | Max R40 resident |
|---|---:|---:|---:|---:|---:|
| 8,192 tight | 472/540 | 472/540 | **483/540** | 30/42 | 8,028 |
| 65,536 moderate | 481/540 | 495/540 | **481/540** | 30/42 | 62,111 |
| 524,288 loose | 484/540 | 502/540 | **504/540** | 36/42 | 106,527 |

At tight cap, R40 has 11 new observed admissions and no lost observed
baseline readouts versus either control. At loose cap it gains two
observed admissions and loses none versus R39. At moderate cap it loses
15 R39-only observed readouts and gains one. R39 admits a 65,536-coefficient
affine state exactly at its state-only cap; R40 also reserves readout and
register entries and cannot allocate that state at an absolute 65,536
resident cap. R40 can still use the streamed graph when feasible. This
difference is not hidden.

| Frozen, same complete cases versus R39 | Cases | Time wins / median R39/R40 | Logical peak wins / median R39/R40 |
|---|---:|---:|---:|
| Tight | 28 | 22 / 1.300x | 17 / 1.355x |
| Moderate | 30 | 18 / 1.216x | 21 / 1.735x |
| Loose | 36 | 28 / 1.268x | 21 / 1.505x |

Loose maximum resident count falls from R39's 327,242 to R40's 106,527
(67.4% lower maximum). The median same-complete R39/R40 RSS ratio is
1.000x tight, 1.013x moderate and 1.026x loose: the actual process-level
memory improvement is modest because metadata/runtime and baseline
imports dominate.

Against R38, median time ratios on complete matched cases were 2.283x,
2.005x and 2.846x, respectively. Median R38/R40 reported logical peaks
were 0.927x, 0.614x and 0.614x; R40's more conservative reported peak is
still often higher than sequential R38. No universal peak-memory superiority
is claimed. Frozen external speed comparison (historical context) includes
17/29 wins at tight, 12/29 at moderate and 26/35 at loose; the other
matches are losses. All revised targets and timeouts are retained.

### Fresh hard non-tree/dense and wide-local panel

12 new circuits (306 queries) include 6 non-tree/dense controls and 6
wide local native circuits spanning 24–128 wires. Strongest available
independent reference uses Aer dense, Aer MPS physical and graph-DFS,
and direct native gate tensor contractions. Original refusals/timeouts
are preserved; fresh independent 64/128 local gate references completed
on retry without truncation.

| Fresh cases | R38 observed | R39 observed | R40 observed | Complete R40 | Max resident |
|---|---:|---:|---:|---:|---:|
| Tight 8,192 | 281/306 | 281/306 | **283/306** | 8/12 | 7,760 |
| Moderate 65,536 | 282/306 | 288/306 | **283/306** | 8/12 | 55,327 |
| Untouched 6 non-tree/dense holdout, tight | 62/90 | 62/90 | **68/90** | 2/6 | 6,948 |

Fresh tight: 4/7 jointly complete wins against R39 (median 1.163x),
7/7 against R38 (median 2.948x), but only 2/7 logical peak wins against
R39 and none against R38. Fresh moderate: 6/8 speed wins against R39
(median 2.118x), only 3/8 logical peak wins. These negative memory results
are part of the evidence. Against fastest completed independent external
references on each fresh admitted case, tight wins 7/8 (median 2.971x)
and moderate 8/8 (median 5.495x); wide 64/128 comparisons rely on direct
gate-tensor retries, not Aer. These timings do not match the same
logical-memory budget.

All 151 returned R40 equal-budget case receipts satisfy their resident
cap. The repeated independent-reference reconciliation has 3,783 external
comparisons (max discrepancy 4.640e-10) and 4,137 same-budget baseline
comparisons (max discrepancy 8.993e-15), all within 1e-8 independent
numerical tolerance. The largest certified interval width is 2.922e-11.
A subprocess timeout is not an admission or proof of impossibility.

### Diagnostic budget ladder: actual 2,048-entry limit

To test the memory/time tradeoff rather than select only favorable cases,
replayed all three original 64-wire trees and all three existing wide
64/96/128-wire local circuits at both 4,096 and 2,048 strict budgets,
**324/324** certified readouts across 12 runs. All 324 compare to the
frozen R39 reference within 6.67e-16. The same algorithm is used, not a
special circuit template.

| Seed / width | Queries | Peak at 4,096 | Peak at 2,048 |
|---|---:|---:|---:|
| 38005 / 64 | 6 | 2,782 | 2,043 |
| 38105 / 64 | 6 | 3,866 | 2,022 |
| 38205 / 64 | 6 | 3,701 | 1,932 |
| 39009 / 64 | 48 | 3,712 | 1,792 |
| 39010 / 96 | 48 | 1,088 | 1,088 |
| 39011 / 128 | 48 | 3,232 | 1,888 |

First three tree circuits need more coherent slices and repeated work under
the stricter cap, with observed 2,048-budget runs roughly 5.8–20 seconds
versus 1.4–5.3 seconds at 4,096 on the shared machine. Local readouts have
very small causal domains and remain fast; this says nothing about dense
arbitrary 128-qubit states.

## Remaining limitations

Dense generic circuits can still exceed separator, work or resident
bounds. A lower memory cap may need many coherent slices and significant
recomputation. Legacy affine routes can admit more cases at a cap boundary
because their memory accounting differs. R40's strict cap is verified on
logical coefficients, not externally imposed physical RSS. Timings are
observed CPU wall measurements including preparation, planning and queries;
subprocess import and concurrent shared-host load affect throughput.
No new physical error correction, quantum LLM advantage, or quantum
hardware claim from this track.

## Explicit opt-in and reproducibility

```python
from axiom_gtc.r40_stream_flow import observables_streamed_flow
r = observables_streamed_flow(n, gates, [(x_mask, z_mask)], basis=0,
    max_live_entries=8192, max_table_entries=8192, max_work=12000000,
    tolerance=1e-8)
```

Linux x86_64 native kernel is used when available; set `use_native=False`
to force the checked portable implementation. Runtime dependency NumPy;
Qiskit/Aer and opt_einsum are independent benchmark-only dependencies.
Build binary via `native/r40_stream/build.sh`.

- [Preregistration](../benchmarks/r40_stream_flow_protocol.md)
- [Frozen tight](../benchmarks/r40_stream_frozen_tight.json)
- [Frozen moderate](../benchmarks/r40_stream_frozen_moderate.json)
- [Frozen loose](../benchmarks/r40_stream_frozen_loose.json)
- [Fresh tight](../benchmarks/r40_stream_new_tight.json)
- [Fresh moderate](../benchmarks/r40_stream_new_moderate.json)
- [Fresh external](../benchmarks/r40_stream_new_reference.json)
- [Fresh external wide retry](../benchmarks/r40_stream_new_reference_retry.json)
- [Holdout tight](../benchmarks/r40_stream_holdout_tight.json)
- [Holdout external](../benchmarks/r40_stream_holdout_reference.json)
- [Budget ladder](../benchmarks/r40_stream_budget_ladder.json)
- [Reconciled summary](../benchmarks/r40_stream_summary.json)

```sh
PYTHONPATH=src python scripts/benchmark_r40_stream_flow.py --panel frozen --budget tight --out /tmp/frozen-tight.json
PYTHONPATH=src python scripts/benchmark_r40_stream_flow.py --panel frozen --budget moderate --out /tmp/frozen-moderate.json
PYTHONPATH=src python scripts/benchmark_r40_stream_flow.py --panel frozen --budget loose --out /tmp/frozen-loose.json
PYTHONPATH=src python scripts/benchmark_r40_stream_flow.py --panel new --budget tight --out /tmp/new-tight.json
PYTHONPATH=src python scripts/benchmark_r40_stream_flow.py --panel new --budget moderate --out /tmp/new-moderate.json
PYTHONPATH=src python scripts/benchmark_r40_stream_flow.py --panel new --references --out /tmp/new-reference.json
PYTHONPATH=src python scripts/benchmark_r40_reference_retry.py --wide --out /tmp/new-reference-retry.json
PYTHONPATH=src python scripts/benchmark_r40_stream_flow.py --panel holdout --budget tight --out /tmp/holdout.json
PYTHONPATH=src python scripts/benchmark_r40_reference_retry.py --out /tmp/holdout-reference.json
PYTHONPATH=src python scripts/benchmark_r40_budget_ladder.py --out /tmp/ladder.json
python scripts/verify_r40_stream_receipts.py
PYTHONPATH=src python -m pytest -q tests/test_r40_stream_flow.py tests/test_r39_shared_flow.py tests/test_r38_pauli_flow.py
```

15 focused tests pass: five R40 (240 independent dense observable checks
across native and portable in-place charts, direct symbolic streamed
buckets on both kernels, exact coherent cuts and query restriction,
tampered liveness rejection, severe cap refusal), five frozen R39 and
five frozen R38. Full repository CI and physical hardware unverified.
