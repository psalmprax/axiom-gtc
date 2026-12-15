# Exact order-three restriction: separately designed synthetic evaluation

The prefilter recovers the same requested diagonal as the task-matched comparator, with a reproducible inclusive win on **one specific family**, not a broad advantage. This evaluation did not change production code. The generator was designed separately from the benchmark implementation and its workloads were fixed before measurement. These cases are synthetic, not an external corpus or a generalization test.

The comparator is the exact prefilter ancestor with a generic singleton-slice trimming attempt and full-input fallback. Both arms include coefficient and sparse-coordinate conversion, exact search, verified certificate encoding, independent public wire replay, and an independent output-coordinate-first exact contraction. Fallback work is charged to elapsed time. Each search call uses the default work cap and at most 256 candidate blocks; the comparator may make two search calls. Valid witnesses need not be byte-identical. Unmatched or exhausted outcomes are not compared as speed wins.

| Family | Result |
|---|---|
| A: coordinate singleton fallback (4) | Both found exact witnesses on all four. Comparable speed; ratios over three processes were 0.988–1.079×. |
| B: mixed witness needs a singleton slice (4) | Three comparable cases: 2.51–2.56× and 2.57–2.66× on the rational variants; 3.48–3.67× on one F31 variant. On the other F31 variant the prefilter certified a witness, while the comparator exhausted its budget in every measured trial. |
| C: mixed witnesses amid dense distractors (4) | Both found exact witnesses on all four. Comparable speed; ratios were 0.941–1.038×. |
| D: global rank-one negative (2) | Both reported no block witness over Q; both exhausted on F31. The rank obstruction is established independently of the search. No speed claim. |

Family B was constructed so removing singleton slices collapses the first flattening to rank one. On full input, the fixed witness maps in the manifest give the target by independent exact contraction. A valid certificate cannot be produced by the trimmed arm on this family. The prefilter returned a verified witness on all 12 positive cases. False-target controls were rejected for every arm/fixture pair where a witness was returned (23 per process, 69 total).

## Reproducibility

From the repository root with full Git history, run:

```sh
python benchmarks/order3_independent_fixtures.py
python benchmarks/order3_independent_holdback.py
```

[Fixed input manifest](order3-independent-manifest.jsonl) (SHA-256 `d7b5d124ce4a720c3717cdd5118492a323fda8fdb84e241bd1bc00f712972947`) and [raw timings from three processes](order3-independent-results.jsonl). Each process used 13 alternating measurement pairs per case after one untimed check per method. The quoted intervals are the minimum and maximum of three per-process median ratios, not confidence intervals. Fixture generation, loading source modules, manifest validation, warm-up, and controls are not timed. Python 3.12.16 on Linux x86-64. The measured candidate certificate module is the same at `7213fd6` and `dd0c327`; the comparator's search uses `9ece84f` as in the earlier [support-baseline experiment](ORDER3_SUPPORT_BASELINE.md). No native or external-library speed claim.
