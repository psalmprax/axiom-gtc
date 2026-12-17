# Opt-in unit-support intersections

`prepare_unit_support_intersection(left_rows, right_columns, inner=k)` accepts
immutable, strictly ordered supports for static binary rows and columns. It
counts exact incidences for selected output pairs, preserving query order and
repeated requests. A common pattern object is compiled once. Values and higher
order tensors are out of scope; use the standard sparse contraction for these.

Indexed sets remain the default. To enable the bitset route, a caller must
both supply a measured `bitset_break_even_calls` (at least two), and expect at
least that many calls. The logical encoded bitset byte limit and input/query
work caps apply. Logical encoded bytes are not Python allocation or RSS; the
API has no automatic router and makes no measurement or persistence claim.

The bounded manual opt-in was exercised on 16 disjoint, changing 4096-query
batches per fresh process drawn without replacement (seed 55042) from
[Stanford SNAP](https://snap.stanford.edu/data/), using undirected, unique
non-loop edges. All counts matched direct set arithmetic. For three fresh
processes on email-Eu-core, median cumulative CPU including setup decreased
from 72.392 ms to 48.407 ms; indexed and bitset warm batch medians were
4.206 and 2.673 ms. Logical bitset bytes: 94,138. On ca-GrQc the candidate
lost (median cumulative 44.354 vs 66.199 ms). wiki-Vote was declined because
201,524 stored arcs exceed the 200,000 support-entry cap. The former profile's
three-call threshold is evidence for its own workload, not a universal value.
Download, parsing and caller-side support normalization were outside this
comparison; query validation and work accounting are timed.
