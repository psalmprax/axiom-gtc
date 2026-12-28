# Independent QEC circuit verification and decoder comparisons

This verification track leaves the R18 candidate, R26 compiler and their frozen benchmarks unchanged. It adds a literal independent Stim exporter, tests and external decoder evidence; no new code, physical hardware, arbitrary-gate fault-tolerance or universal decoder superiority is claimed.

## Reference replication before AXIOM tests

The pinned Tesseract development release 0.1.1.dev20261214041958 was installed in an isolated Python target. The original PyPI wheel hash is recorded in the evidence. The [upstream Tesseract example](https://github.com/quantumlib/tesseract-decoder#using-tesseract-with-sinter) uses the Stim rotated surface-code X-memory circuit, 3 rounds and p=.005 Clifford depolarization only. Both decoders received the same 30,000 new samples per distance.

| Distance | Upstream illustrative Tesseract errors / 10k | Independent Tesseract errors / 30k | PyMatching errors / 30k |
|---:|---:|---:|---:|
| 3 | 42 | 130 | 193 |
| 5 | 10 | 28 | 58 |
| 7 | 5 | 11 | 23 |

All three reported 95% Wilson intervals overlap the independently measured intervals. This supports statistical replication of the README example, not exact replay of its random samples or every claimed paper result.

## Independent physical circuit construction

For each ordinary CSS schedule, derive check support from literal data/ancilla CNOT incidence (not the native backwards fault-signature code); build an independent complete Stim stabilizer preparation from the code's check rows and corresponding logical basis. Preparation of this input code state is ideal and is not included in the extraction fault model. Emit every actual reset, CNOT, readout, idle and optional correlated-idle mechanism in the fixed physical schedule. The observable at the final boundary is derived only from noisy destructive data measurement, never an unavailable ideal terminal syndrome. Opposite-basis extraction bits are included only in the joint view.

The exported detector counts and exact native single-fault signatures were independently cross-checked on 580 deterministic physical fault cases, including all data readout fault positions on both memory axes for all three schedules. All matched. No-noise checks, signed logical labels, projected joint/split detector-model marginal equivalence and unsupported-input refusals are tested. The sample receipts contain packed detector histories and actual logical truth; all decoder arms use identical per-circuit shots, with split observations projected from the same joint samples. Cross-code samples are not paired because physical circuits differ.

## Actual independent fixed-memory panel

The native decoder is AXIOM's existing R18 split-fast-portfolio, not a new decoder. The bounded Tesseract comparison uses pqlimit=5000, det_beam=10, one detector order, beam climbing, no revisit, merged errors, sparsification/base degree 3; record the exact config because the unrestricted default joint decoder exceeded the practical runtime budget in the pilot. Conditions: 3 rounds, equal per-location rates for CNOT, idle, preparation and readout; 1,000 shots per memory basis per arm at p=.002 and 600 at p=.005. R18 cross2 and R17 each use 64 data/12 logical/128 physical wires. BB72 uses 72 data/12 logical/144 total wires. Do not equate these unequal wire budgets.

| Geometry | p | Shots (two bases) | AXIOM native failures | Tesseract split failures | Tesseract joint failures |
|---|---:|---:|---:|---:|---:|
| R18 cross2 | .002 | 2000 | 1 | 7 | 83 |
| R17 original | .002 | 2000 | 8 | 18 | 94 |
| BB72 native | .002 | 2000 | 4 | 4 | 1 |
| R18 cross2 | .005 | 1200 | 118 | 211 | 658 |
| R17 original | .005 | 1200 | 137 | 230 | 637 |
| BB72 native | .005 | 1200 | 67 | 68 | 40 |

Same-decoder cross2 versus R17 shows a favorable direction in native and bounded split arms under both rates, but the independent BB72 reference outperforms cross2 at high noise. Confidence intervals and paired within-circuit rescue/regression counts are recorded; small low-rate counts do not establish universal superiority. Bounded Tesseract joint is particularly unsuitable for the studied shear8 geometry under the limited search budget; this is a negative result, not a claim against unrestricted Tesseract algorithms. It is substantially better on the BB72 joint detector model. PyMatching correctly refuses the non-graphlike detector hyperedges in all these custom designs under strict decomposition; no error terms were discarded to force an unfair comparison. Its successful surface-code results remain available above.

Independent repeat at p=.005, 300 shots per basis per code, split only: cross2 AXIOM 52/600 and Tesseract 102/600; R17 73/600 and 130/600; BB72 45/600 and 39/600. The low-noise cross2 default external split decoder had 0/256 failures on a common 128-shot prefix per axis, versus bounded Tesseract 1/256; its high-noise default split and unrestricted joint attempts were stopped after several minutes without a returned result. The failed/aborted runs are not assigned an accuracy score. Native split-fast portfolio is much slower than bounded split Tesseract (e.g. cross2 low-rate 76.72 s vs 5.69 s), so decoder latency must be charged alongside failure counts. Shared host CPU timing is descriptive, not isolated hardware benchmarking.

A small additional control samples actual mutually exclusive correlated idle errors at p=.0001 together with p=.002 other gates, using Stim's explicit chained Pauli mechanism and approximate disjoint-error DEM for decoding. Both native and bounded split had 0/200 failures; this sample is too small to establish superiority.

Total: 90,000 upstream-reference shots, 9,600 main actual-code basis-specific shots, 1,800 repeat split shots and 200 correlated-control shots. The separate default split prefixes reuse main samples, so they are not added as independent shots. The 100-shot development pilot is excluded from all headline totals.

## Reproducibility and next gate

Install the optional exact pinned versions in an isolated target using scripts/requirements-independent-qec.txt. Run benchmark_tesseract_reference.py, audit_independent_stim_qec.py, benchmark_independent_qec.py and benchmark_tesseract_split_budget.py from the repository root with PYTHONPATH=src:scripts and optional-package path. The exact JSON receipts and sample NPZ files live under docs/evidence/independent-qec-check/. Run scripts/summarize_independent_qec.py to verify sample hashes and reproduce aggregate statistics. All 100 scoped tests passed, including three new independent Stim tests and the prior 94 plus three kernel benchmark receipt tests; 1 optional torch test skipped and 11 subtests passed. The kernel agent independently ran 27 native CSR regressions as well.

The independent decoder is now a benchmark oracle, not a promoted replacement. Next work should target shape-aware detector sparsification/search budgets or hybrid validated candidate paths, and compare under matched latency and identical noise. Real hardware noise calibration, scalable fault-tolerant logical operations and adaptive branching are still outstanding. Preserve the frozen R26 score and earlier R18 evidence until new results justify a change.
