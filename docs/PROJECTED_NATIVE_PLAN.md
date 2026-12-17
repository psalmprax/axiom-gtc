# Optional native execution for prepared sparse projections

For a fixed-pattern contraction with requested coordinates, call
`plan.selected_values_plan().execute(left_tuple, right_tuple, native=engine)`
with a trusted `NativeEngine`. Without `native=`, behavior is unchanged.
The optional ABI-10 symbol folds the existing packed little-endian stream
in the original order; no new native plan or persistent copy is created. It
decodes either index width, checks indices and buffer counts, and uses checked
signed 64-bit multiplication and addition. A word overflow discards scratch and
replays the exact Python fold. Rationals, coefficients beyond the word range,
oversized native buffers, and old libraries use that same fallback. ABI
version, global-validation behavior of the original plan, packed caps, and
mathematical bit limits are unchanged.

The native path reads only referenced slots. The packed term stream is passed
without copying through ctypes, but the referenced input coefficients are
gathered, checked and packed into temporary word buffers on every call; output
scratch is converted back to a Python tuple. The native input/output limits
bound binary coefficient and scratch bytes for this route, not total process
memory, total application storage, or the exact Python fallback's memory.

## Matched pilot

Six unchanged synthetic families from [the previous pilot](PROJECTED_SPARSE_PLAN.md),
eight input frames per family, three benchmark processes, nine rotating timed
calls per arm per process. Every timed result was checked against the case's
coordinate-wise oracle. Timing includes Python work, packing, native execution,
and conversion back to a tuple. Setup is separate and includes pattern
construction for both prepared arms. Linux x86-64, Python 3.12.16, GCC 14.2,
`-O3 -DNDEBUG`. [Raw timing, allocation and RSS records](projected-native-plan.jsonl).

| Case | Indexed selected µs | Packed Python µs | Packed native µs | Native vs indexed | Calls to recoup setup vs indexed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Skew scattered | 204.16 | 127.28 | 156.29 | 1.31× | ~45 |
| Skew contiguous | 290.35 | 206.19 | 159.23 | 1.82× | ~18 |
| Near full | 1889.27 | 987.92 | 237.78 | 7.95× | ~6 |
| Full query | 2156.43 | 1085.03 | 238.15 | 9.06× | ~8 |
| Tiny cancellation | 3.08 | 2.94 | 6.42 | 0.48× | Never in this sample |
| Wide block slice | 445.43 | 230.20 | 224.11 | 1.99× | ~73 |

Wall times are medians of process medians, with ratios calculated from those
medians. Break-even divides the difference in setup medians by the steady
per-call saving and rounds up. These estimates are not dispatch thresholds.
On the wide case the matched native-to-packed-Python gain was only 3%; it
does not establish the 3× wide target. The near-full and full-query cases
were also 5.68× and 5.79× as fast as the native one-off full contraction plus
extraction, respectively (warm repeated setup amortized only for the plan).
For a new pattern or few calls, prefer a lower-setup route.

Packed prepared storage is identical between native and Python. On the wide
case, measured native peak RSS was 25.08 MB vs 25.08 MB indexed and 24.99 MB
packed Python; traced allocation peak was 1.82 MB native and 0.99 MB indexed.
The native route did not demonstrate a 2× RAM reduction. It adds binary
scratch, does not create persistent output storage, and provides no measured
disk, energy or monetary saving. Tiny/scattered regressions and higher
near-full traced peaks rule out a blanket switch. Next evidence gate:
independent workload and reuse selection, then representative memory/energy
and persistent-byte trials.

```bash
PYTHONPATH=src python benchmarks/projected_sparse_plan.py \
  --native build/native/libaxiom_gtc_native.so --rss
```
