# Projection selector on public sparsity patterns

Test data: NIST Matrix Market
[BCSSTK01](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc1/bcsstk01.html),
[WEST0479](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/chemwest/west0479.html)
and [1138_BUS](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/psadmit/1138_bus.html).
Their 48, 479, and 1,138 row inputs contain 400, 1,888, and 4,054 nonzeros
after symmetry expansion and removal of explicit zeros. The tool pins
each compressed fixture's SHA-256; no external data is bundled.

Seven cases use patterns of A and its transpose, with diagonal, scattered,
or sampled structurally possible multiplication queries. Most coefficients
are deterministic synthetic integers in [-17,17]. The BCSSTK01 decimal case
uses its exact textual rational coefficients times small integer factors.
Changing left and right coefficient frames need not be transposes of each
other. These are pattern-derived workloads, not a physical solution or a
user production trace.

The small-integer cases include native SciPy CSR multiplication followed by
extraction. The benchmark separately confirms every input fits its fixed
coefficient regime and that length × 17² fits signed int64, so that comparison
is exact. SciPy reuses prepared structure but reconstructs value arrays
each call and computes the full product. It is not compared as an exact
rational backend. The checked AXIOM packed path falls back to exact
reference arithmetic on rational values. The indexed comparison computes
only requested coordinates. All methods were checked against an
independent per-coordinate exact dot.

## Protocol and limits

Three process runs per case, four calibration frames and four different
held-back coefficient frames per same topology. Four rotating repetitions
per arm. Pay setup plus 1, 16, or 96 calls on the held-back values. CPU
measurements charge setup and result extraction, but not the up-front
profile calibration. Fresh per-job calibration would reduce or erase
some gains. Data are Linux x86-64, Python 3.12.16, SciPy 1.17.0, single
thread environment. We do not extrapolate to production or physical RAM.

The old strict-all selector abstained in 27 of 63 process/call cells
and recommended indexed in 18, SciPy in 15, and packed native in three.
On the dense-query BCSSTK01 word case at 96 calls the packed path was
chosen on every process, at **0.138×** the indexed CPU (median of paired
ratios, about 7.2× as fast); the selected decimal case did not show a
reliable improvement. Several short or scattered cases stayed indexed.
SciPy won many selected cases. There is no global winner.

On two longer support-query cases, differing fast-mode ranges overlapped
despite both being substantially lower than indexed. The optional
`default_route` policy was added after observing that limitation and
replayed on the same captured measurements. The replay is not a new
independent policy holdout. It switched **7 of the 27 abstentions** across
the 63 cells; the remaining abstentions stayed indexed. None of the
seven switches lost to indexed in these measurements, but one chosen
route used 1.62× the CPU of the actual fastest route. A better-than-default
recommendation must not be reported as a fastest-route certification.

| Request pattern at 96 calls | Default-aware CPU vs indexed | Observation |
| --- | ---: | --- |
| BCSSTK01 support, exactly bounded words | 0.138× | Existing selector already chose native packed. |
| WEST0479 support, exactly bounded words | 0.311× | All three process runs recover a previously missed win. |
| 1138_BUS support, exactly bounded words | 0.456× | All three runs choose SciPy over the indexed fallback. |
| BCSSTK01 support, rational coefficients | 1.000× | Both policies retain indexed on abstention. |

No system default changed. Validate the opt-in rule with genuinely new
caller patterns, execution environments and profiling economies before
using it automatically.

[Raw timing data](projected-matrix-market.jsonl) ·
[Decision replay](projected-matrix-market-replay.jsonl).

```bash
mkdir -p /tmp/gtc-mm
for name in bcsstruc1/bcsstk01 psadmit/1138_bus chemwest/west0479; do
  curl -fsSL "https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/$name.mtx.gz" \
      -o "/tmp/gtc-mm/${name##*/}.mtx.gz"
done
for run in 1 2 3; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
      python benchmarks/projected_matrix_market.py --matrices /tmp/gtc-mm > "/tmp/gtc-mm/run$run.jsonl"
done
PYTHONPATH=src python benchmarks/projected_matrix_market_replay.py /tmp/gtc-mm/run*.jsonl
```
