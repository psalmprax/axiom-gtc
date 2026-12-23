# Faster exact planning through a pair index

The optional `indexed=True` argument to [solve](../src/axiom_gtc/interval_policy.py) accelerates the remaining search once only a one-action completion can beat the current best cost. The original implementation remains the default. All inputs use the [same closed interval contract](interval_policy.md).

For each pair of states, store the actions whose two closed intervals overlap as a bit set. Bits are ordered by price and then by action ID. A single action separates all remaining states if its bit survives removal of every live pair's overlapping actions. The lowest surviving bit is therefore the first feasible action in the original order. Missing entries are built only as needed. Positive prices give the cutoff for skipping further multi-step branches. The implementation charges skipped comparisons exactly as the original search would have, preserving results under interrupted budgets. The visit counter measures equivalent search work, not physical instructions.

## Full planning performance

Median wall time in milliseconds over eight rotated measurements after warmup. Each variant builds its own masks, and the indexed variants build their own pair tables. The same policies, costs, visits, and statuses were required, with separate replay over all observation cells. Setup of the simulated inputs, native compilation and replay checks were outside the timed interval.

| MAG-GRAV input | Original | Native masks only | Index only | Both | Index speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal, equal costs | 9.78 | 9.64 | 3.98 | 3.58 | 2.46× |
| Unequal channel prices | 1,239.62 | 1,196.67 | 292.93 | 294.26 | 4.23× |
| Paired calibration | 656.60 | 614.92 | 49.39 | 53.97 | 13.29× |

The pair index gave the largest consistent improvement in these three workloads. It adds memory and preparation overhead. It can provide little benefit on easy workloads requiring very few terminal searches. The validation suite compares 1,000 randomized small problems, budget cutoffs, byte boundaries, and a final separating action at rank 4,096. A separate existing suite compares the baseline against exhaustive small examples.

## Isolated CPU kernel

The new [C implementation](../benchmarks/interval.c) forms the same unsigned 64-bit masks with fused signed integer comparisons. A runtime feature check exposes a scalar version, AVX2 and AVX-512 when supported. All available implementations agreed with the reference at every width from 1 to 64. Compile only a trusted checkout. Explicit backend functions must produce correct masks. Shape and dtype checks cannot establish correctness.

| Actions × states | NumPy broadcast, µs | Packed NumPy, µs | AVX2, µs | AVX-512, µs |
| --- | ---: | ---: | ---: | ---: |
| 128 × 24 | 223.77 | 240.84 | 17.54 | 15.53 |
| 256 × 64 | 2,563.39 | 1,028.46 | 124.22 | 72.94 |
| 4096 × 64 | 70,629.97 | 28,151.21 | 1,967.62 | 1,406.52 |

Each entry uses 15 rotated measurements, prevalidated inputs and output allocation. Machine characteristics and scheduler noise affect latency. The large gains on isolated masks were much smaller inside full planning. These are CPU measurements on an AMD EPYC 9V74 host with Python 3.12.16 and NumPy 2.3.5. CUDA remains unmeasured.

## Reproduce

From AXIOM-GTC, supply the matching MAG-GRAV checkout for the three planning cases. The native benchmark uses a Linux C compiler. It creates a temporary shared library and requires no installation. The regular NumPy path needs no compiler.

```sh
export PYTHONPATH=src:../mag-grav OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_indexed_policy.py
python benchmarks/interval_native.py
python benchmarks/bench_interval_planner.py
```

[Full planner data](../benchmarks/results/interval_planner.json) and [kernel timing samples](../benchmarks/results/interval_native.json) record timings and the tested backend. For existing callers, adding `indexed=True` to `solve` is sufficient. The optional native backend can be passed explicitly as `backend=kernels["avx2"]` inside the benchmark module's `with engine() as kernels` block when that key is available.
