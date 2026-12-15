# Prepared coordinate contraction with requested-output pushdown

Use a prepared plan when coordinate patterns and contraction axes stay fixed
while values change. Use projection when only a known set of outputs is needed.
Requested coordinates are sorted and unique; the plan records explicit zeros for
requested entries and makes no claim about any unrequested output.

```python
from axiom_gtc import SparseTensor, prepare_coordinate_contraction

a = SparseTensor((2, 2), (((0, 0), 2), ((1, 1), 3)))
b = SparseTensor((2, 2), (((0, 1), 4), ((1, 0), 5)))
plan = prepare_coordinate_contraction(a, b, (1,), (0,), output_coordinates=((0, 1), (1, 1)))
assert plan.execute((2, 3), (4, 5)).values == (8, 0)
hot = plan.selected_values_plan()
assert hot.execute((10, 3), (4, 5)) == (40, 0)
```

Replacement values are aligned with each canonical input pattern. The original
plan validates all replacement values. The opt-in values-only view accepts
immutable tuples of the fixed lengths, reads and validates **only** referenced
slots, and returns a tuple aligned with the original requested coordinates.
Keep those coordinates with the result. It does not certify the other slots or
the full tensor.

Preparation checks caps on logical join visits, structural terms, outputs and
packed payload before returning a plan. The full path retains the reference's
canonical per-output fold and intermediate nonzero-output limit. The projected
path pushes the requested free-coordinate suffixes into the join, so it never
multiplies unrequested terms or creates their output entries. Replacements can
contain integers or fractions and zeros. The integer fast path bounds all
partial sums before using unchecked Python integer operators; otherwise checked
exact arithmetic retains the reference accumulation order. Logical counts and
packed index bytes are **not** a process-memory cap. If both plan objects are
retained, both payloads count toward an application's own memory budget.

## Reproduction and comparators

Build the release library for the optional native comparator, then run:

```sh
python benchmarks/projected_sparse_fixtures.py
PYTHONPATH=src python benchmarks/projected_sparse_plan.py --native build/native/libaxiom_gtc_native.so --rss
```

The [fixture manifest](projected-sparse-fixtures.jsonl) fixes 48 synthetic
integer frames. The cases include scattered and contiguous sparse demand,
90%-full and full demand, structural zeros, exact cancellation and a larger
block-direct-sum case with demand in only two of twelve blocks. No timings
were used to pick the first five fixture patterns. The scale case is a separately
specified extension. Verify outputs against an independent coordinate-by-coordinate
dot. Time native and Python full contractions including operand reconstruction and
selection, a cached indexed dot that computes only the requested outputs, and the
two prepared paths. The indexed comparator assumes the fixture's known small
integers; it does not claim independent arbitrary-coefficient validation.

GH Actions tests correctness and native compatibility; they do not enforce a
speed threshold. Local timing is descriptive, not a general superiority claim.

## Measured result on the fixed workload

Three processes each recorded nine rotating trials per method and case,
covering every changing-value frame. Median of the per-process medians,
in microseconds per execution, excluding the separately measured setup:

| Requested outputs | Python full | Native full | Cached indexed dot | Prepared checked | Prepared values-only | Estimated calls to repay setup vs indexed dot |
|---|---:|---:|---:|---:|---:|---:|
| Scattered sparse | 9,400 | 1,181 | 154 | 374 | 106 | 40 |
| Contiguous sparse | 9,533 | 1,163 | 236 | 487 | 195 | 61 |
| Near full | 9,716 | 1,363 | 1,828 | 2,358 | 985 | 12 |
| Full | 9,579 | 1,372 | 2,101 | 2,656 | 1,076 | 11 |
| Cancellation control | 22.8 | 33.4 | 3.1 | 9.0 | 3.1 | No measured crossover |
| Wide block slice | 123,747 | 16,493 | 413 | 2,668 | 224 | 74 |

The wide case admits **862 products rather than 94,752** in the full
contraction: 110× fewer. The values-only view was about 74× faster than
materializing the full result through the existing native API, but the
stronger indexed comparator also avoids those products. The meaningful
warm speedup versus that comparator was **1.85×** on the wide case,
with a 1.65–1.96× range across process medians. The other four nontrivial cases showed 1.21–1.95× warm gains against
the indexed comparator. The cancellation control varied around parity. The setup crossover is a linear estimate
`(setup_delta)/(median_per_execution_saving)`, rounded up, not a
guaranteed end-to-end speedup. It includes building input templates and
the values-only view; cold calls should not pay setup blindly.

The wide case's packed retained view was **11,120 bytes**, versus
13,520 bytes for its checked plan. Eligible views use 8 rather than 12
bytes per packed term by narrowing local referenced indices to 16 bits;
original source indices and output slots stay 32-bit and wider local
indices fall back safely. The projected coordinates are retained by
the caller, not copied into the values-only view. This is a packed
in-process payload count, not a disk footprint. Wide peak traced Python
allocations (setup plus execution) were **1.82 MB** for values-only,
**6.46 MB** for native-full and **0.99 MB** for cached indexed dot.
Fresh-process RSS was indistinguishable in this test. Near-full and full
projections used more traced Python memory than native-full.
The stronger baseline and those controls rule out a general claim of
3× faster end-to-end time or 2× lower process RSS. Keep the new path
opt-in.

[Raw timing and memory readings](projected-sparse-plan.jsonl).
Peak RSS and Python-traced allocation peaks were collected in separate
subprocesses so the tracer does not inflate the RSS comparison. RSS
includes the interpreter, fixture and setup. Host: Linux x86-64, Python
3.12.16; native library built with GCC 14.2.0 (-O3) and GMP 6.3.0.
