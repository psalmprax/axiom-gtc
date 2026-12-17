# Build exact selected values directly

```python
from axiom_gtc import prepare_coordinate_selected_values

view = prepare_coordinate_selected_values(
    a, b, (1,), (0,), output_coordinates=query, max_plan_bytes=16_000_000
)
values = view.execute(a_values, b_values)  # or native=engine
```

This opt-in constructor skips the parent plan's coordinate buffer and
unremapped term stream. It validates sorted, unique requested coordinates,
keeps caller output order including structural zeros, and returns the same
scoped execution object as the parent-derived route. Only participating
input slots are read or validated during execution. Full computation
and whole-input validation remain separate. Both count structural work,
terms and outputs. The direct packed-byte budget includes just the remapped
terms and referenced source indices. It expands an existing compact stream
only when actual distinct references reach a 17-bit local index. Expansion
is budget-checked first. This is not a cap on join/remap dictionaries,
temporary allocator overhead, or process memory.

## Same-plan setup comparison

All six unchanged synthetic patterns produced **identical packed plans**
by both routes in this comparison. An independently computed per-coordinate
oracle checked all eight frames, and additional tests cover 120 mixed-axis
integer/rational cases, cap boundaries, and a 65,537-reference expansion.
The benchmark alternated constructor order across eight pairs per case in
three fresh processes. Setup includes creation of both canonical input
patterns; values-only execution is the same code in both arms. Trace and
RSS were measured in separate fresh child processes over setup and
eight calls to the native path. [Raw setup and memory records](projected-direct-setup.jsonl).

| Case | Parent + derived setup µs | Direct setup µs | Parent peak traced kB | Direct peak traced kB |
| --- | ---: | ---: | ---: | ---: |
| Skew scattered | 2020 | 1950 | 216 | 230 |
| Skew contiguous | 2506 | 2433 | 207 | 230 |
| Near full | 9896 | 9285 | 927 | 651 |
| Full query | 10684 | 9796 | 994 | 690 |
| Tiny cancellation | 55 | 50 | 12 | 12 |
| Wide block slice | 14436 | 14001 | 1818 | 1862 |

Setup values are medians of process medians, rounded. Traced Python peaks
include temporary allocation; kB is decimal. Near/full traced peaks decrease
by 30–31%; their single-sample process RSS only drops 1–2%. Other families
do not consistently use less memory, and the wide case peaks slightly higher
under tracing. Persisted payload size is unchanged in these fixtures. No
additional execution-speed, disk, energy, or cloud-cost saving is implied.

```bash
PYTHONPATH=src python benchmarks/projected_direct_setup.py
PYTHONPATH=src python benchmarks/projected_sparse_plan.py \
    --native build/native/libaxiom_gtc_native.so --worker full direct_native --trace-allocations
```
