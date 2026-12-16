# Faster exact matrix projection setup from canonical coordinates

For callers that already have sorted unique coordinate tuples, the opt-in
`prepare_canonical_coordinate_matmul` builds an exact values-only projected
matrix product plan directly. It does not construct placeholder
`SparseTensor` coefficients or use general contraction-axis slicing.
It intersects integer-key row/column supports only for requested positions
and uses the same bounded packed execution object as the general direct plan.
This is not a full contraction or global value validation.

```python
from axiom_gtc import prepare_canonical_coordinate_matmul
p = prepare_canonical_coordinate_matmul(
    (2, 2), (2, 2), ((0, 0), (1, 1)), ((0, 0), (1, 1)),
    output_coordinates=((0, 0), (0, 1)),
)
assert p.execute((3, 5), (7, 11)) == (21, 0)
```

All input and requested coordinate arrays are immutable exact tuples;
indices are sorted, unique, zero-based and in range. For a requested
cell, either support traverses contracted indices in increasing order,
preserving checked intermediate arithmetic in the original per-output fold.
The plan checks only participating entries at execution, including the
usual exact Python fallback when the native signed-word path is inapplicable.
The preparation cap charges input and query rows plus the smaller support
size for each query, *not* the general contraction's work-accounting rule.
Structural term, output and packed-byte ceilings remain explicit; they
are not process-memory ceilings. No current default route changed.

## Matched measurement

Three seeded constructed 1,536 × 1,536 patterns; three fresh processes
with 32 rotated warm calls. Both prepared arms used the same loaded
native kernel. Data conversion for SciPy includes reconstructing values
and extracting requested output; indexed and both packed arms return
the same scoped tuple. Every timed comparison matched an independent
Python coordinate oracle. An additional 750 seeded mixed integer/rational
comparisons cover rectangular shapes, empty cases and scoped overflow
behavior; unit tests also check cap boundaries and malformed coordinates.

| Fixture | Generic plan setup | Canonical setup | Generic/canonical warm | Identical packed payload |
| --- | ---: | ---: | ---: | ---: |
| 64 scattered requests | 35.81 ms | 6.06 ms | 0.0125 / 0.0067 ms | 16 bytes |
| Banded | 46.53 ms | 9.70 ms | 0.0518 / 0.0357 ms | 1,568 bytes |
| Clustered | 79.77 ms | 30.44 ms | 1.453 / 1.451 ms | 257,420 bytes |

These are medians of process medians, CPU time. The 2.6–5.9× improvement
is in **setup relative to AXIOM's general prepared projection**, not
the matrix multiplication arithmetic or a blanket baseline win. On the
clustered fixture, canonical setup plus one call was 31.89 ms versus
11.60 ms for the SciPy route and 9.05 ms for indexed. The estimated
setup break-even versus SciPy was roughly 33 calls on this fixture
(assuming stable warm costs). Calendar latency, physical memory,
energy, external storage and production bill savings were not measured.

[Raw timing data](canonical-coordinate-matmul.jsonl).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python benchmarks/canonical_coordinate_matmul.py
```
