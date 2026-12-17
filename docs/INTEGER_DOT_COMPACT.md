# Compact exact integer dot: omit zeros and per-value padding

```python
from axiom_gtc import NativeEngine, prepare_compact_dot_operand, prepare_sparse_dot_operand

engine = NativeEngine("build/native/libaxiom_gtc_native.so")
left = prepare_compact_dot_operand([0, 7, 0, -2])
right = prepare_sparse_dot_operand(4, ((1, 3), (3, -4)))
assert engine.dot_compact(left, right) == 29
```

These opt-in operands have the same maximum logical length and 4,096-bit
coefficient/sum bounds as the fixed binary route. They store a canonical
unsigned maximum followed by nonzero values with a sign and minimal
byte length. When support is not full, each record also carries an
increasing coordinate; omitted coordinates are zero. The sparse producer
accepts sorted, unique nonzero coordinate/value pairs without allocating a
dense vector. The dense producer scans its input and drops zeros.
Only in-process immutable operand objects are supported; this is not a
persisted or versioned exchange format. Rebuild older native libraries
for the optional `gtc_dot_compact` ABI-10 symbol.

The kernel merge-scans both records in coordinate order. When heads have
different indices, the lower one cannot match any later element on the
other side. When they match, GMP accumulates that product once. All records,
including unmatched ones, have their framing, canonical magnitudes, and
declared maximum checked before publication. The proof
`n * max(abs(a)) * max(abs(b))` bounds all partial sums and applies even
to disjoint supports. Work admission counts the logical length, not only
matched products. Input and output byte limits cover transport, not RSS.
On error there is no partial result. Fixed-width `dot_binary` and all
default routes are unchanged.

## Matched measurement

The four fixtures from the [width dispersion study](INTEGER_DOT_BINARY.md)
use length 2,048 and 12 changing left vectors with a single retained right
vector. Three fresh timing processes ran seven rotated trials per route.
Every result was checked against a separate dense integer fold. Values
below are median-of-process medians. These routes include preparation of
each left input from dense Python values, excluding retained right setup.

| Input family | Fixed RHS ms | Compact RHS ms | FLINT RHS ms | Indexed Python RHS ms | Fixed/compact RHS bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced 1,024 bits | 11.262 | 22.298 | 16.123 | 28.606 | 264,320 / 266,368 |
| Left 31 bits, right 1,900 | 5.139 | 13.625 | 3.819 | 6.547 | 489,710 / 491,758 |
| Mixed, 1% wide | 6.889 | 13.215 | 2.916 | 3.426 | 489,710 / 15,178 |
| Mostly zero, 1% wide | 6.044 | 1.087 | 2.785 | 0.565 | 489,710 / 5,118 |

Sparse right payload fell **98.95% vs fixed binary** and **67.0% vs decimal
tokens** (15,521 bytes). Time including new left packing was 5.56× as fast
as fixed binary and 2.56× as fast as FLINT in this fixture, but indexed
Python was faster. With both sides already prepared, sparse binary fell
from 1.166 to 0.090 ms per 12-call batch (FLINT 0.155 ms). When the source
already provides cached nonzero coordinates, a separate comparison
charged compact left packing from that representation: 0.288 ms vs
0.023 ms for a Python lookup loop on the same coordinates. The Python
controls do not implement AXIOM's validation/byte-budget contract. No
claim of superiority over a tuned sparse kernel follows.

For the mixed dense fixture compact bytes fell **96.90% vs fixed** and
**40.7% vs decimal tokens**, and both-inputs-prepared time improved
(1.444→0.766 ms). It still lost to reused FLINT matrices (0.219 ms).
Preparing new mixed inputs was slower than both other native routes.
For uniform vectors retain fixed-width packing where it wins.

Fresh-process sparse peak Python allocations fell from 1,724,026 to
32,649 bytes. Mixed traced peak fell from 1,726,546 to 800,821 bytes.
Sampled total process RSS was approximately 35.8–35.9 MB for both
methods in both cases; interpreter and input data are included. Tracing
does not account for all native allocations. Neither durable disk nor
billing savings were measured. No benchmark controls algorithm dispatch.

[Raw timing and memory evidence](integer-dot-compact.jsonl).

```bash
PYTHONPATH=src python benchmarks/integer_dot_compact.py
PYTHONPATH=src python benchmarks/integer_dot_compact.py --memory trace sparse-wide compact
```

## Faster full-support packing

The full-support dense producer writes each magnitude directly into a
bounded output buffer rather than keeping the entire intermediate record
list. It emits exactly the same bytes and shares the same checked native
arithmetic. The zero-containing and sparse-source routes retain the
existing packing scheme; defaults are unchanged.

Same fixtures as above, three processes and seven rotated trials per arm.
Each timed pack was compared byte for byte with the pinned old producer;
each timed dot was checked against a separate integer fold. Both reused-RHS
arms re-pack all 12 new left inputs. Values are median batch milliseconds.

| Inputs | Prior pack only | Direct pack only | Prior compact dot | Direct compact dot | FLINT reused RHS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced 1,024 bits | 16.25 | 11.00 | 22.56 | 16.21 | 16.87 |
| Left 31 bits, right 1,900 | 12.41 | 5.81 | 13.78 | 7.27 | 3.95 |
| Mixed, 1% wide | 12.52 | 5.60 | 13.20 | 6.38 | 3.05 |
| Mostly zero, 1% wide | 1.01 | 1.00 | 1.10 | 1.10 | 2.89 |

For mixed inputs the full batch took about half the time, but the
compact route still did not beat FLINT. This eliminates an intermediate
record list, not the packed result or a measured amount of total RAM.
No portable crossover, on-disk saving or energy saving is claimed.

[Raw paired evidence](integer-dot-compact-packing.jsonl).

```bash
git show c8d1554d5b1fd159570c2ee7a7e93c82c83d9b1f:src/axiom_gtc/binary_dot.py > /tmp/old-ax-binary-dot.py
PYTHONPATH=src python benchmarks/integer_dot_compact_packing.py --baseline /tmp/old-ax-binary-dot.py
```
