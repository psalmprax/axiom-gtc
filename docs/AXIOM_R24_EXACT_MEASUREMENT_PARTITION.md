# AXIOM R24 — Exact measurement partition and streamed affine certificates

## Result and rating

R24 is an opt-in research compiler extension on the frozen R22/R23 circuit panel, not a physical quantum computer or a universal superiority theorem.

| Metric | R23 | R24 |
|---|---:|---:|
| Single-observable CX wins/ties/losses (144) | 62/53/29 | 86/56/2 |
| Single-observable depth wins/ties/losses (144) | 83/43/18 | 95/45/4 |
| Joint CX wins/ties vs matched conventional (24) | 14/10 | 16/8 |
| Joint CX count, 72 settings | 3529 | 3392 |
| Depth-optimized aggregate maximum depth, 72 settings | 2123 | 2097 |
| Strict fixed-cap rating (same weighting) | 8.5125 | 8.8389 |
| Measured-memory sensitivity rating | — | 8.9361 |

The new exact conventional partition baseline also improves to 3622 CX (previous conventional 3746); R24 beats this stronger matched baseline by 6.35% and R23 by 3.88%. The depth-optimized aggregate maximum depth is 2097 vs the improved conventional 2278; aggregate sequential depth is 5382 vs R23 5352, so the depth objective has a real trade-off. Report all metrics. The 9.0 gate is not achieved; no rounding up.

## Method and evidence

1. Exact finite-catalog partition: enumerate compatible commuting subsets of the six Pauli observables. For each remaining mask and settings budget, choose a group containing its least-indexed element and extend the optimal Pareto front of the complement. Retain all non-dominated vectors (CX, total gates, maximum depth, sum of circuit depths, settings); extension is monotone in these metrics. Induction proves optimality over the admitted catalog. The routine refuses when explicit work/frontier caps are exceeded. This is not a proof of globally minimal circuit synthesis, shot costs, or accuracy outside the catalog.
2. Adaptive segmented charts: preview prospective cuts with circuit geometry and gate-count objectives, independently compile and verify the selected routes. A second pass tests boundaries around prior cuts and terminal Clifford blocks, retaining previous candidates. Selection uses gate counts and structural properties rather than target expectation labels. The 23 small/structured cases and two line-routing cases admit every compatible subset (21 each). The 64-wire spin-dynamics case uses only 8 of 21 verified subsets in both arms, explicitly, to avoid excessive independent MPS validation costs. The exact partition result there is limited to this subset catalog.
3. Streamed affine coefficients: pairwise disjoint amplitude updates in bounded chunks avoid full-vector temporary arrays. Selected Pauli moments are also reduced in chunks with the same conservative norm/roundoff envelope. Sparse fallback and refusal remain. Tests compare bit-identical state updates to the existing vector implementation and independent dense calculations. On the ten frozen workloads that contained 31 refused R22 observables, all 31 now certify at *lower measured traced allocation peak for each workload*. Example dense 12 wires: 622,728 → 137,056 bytes; hardware 12 wires: 516,164 → 169,188 bytes. The old Heisenberg cap was 512 retained terms, the new affine cap is 4096 amplitudes with chunk 128. Traced Python/NumPy allocation is not peak RSS, universal memory, or equal coefficient count. Therefore this is a sensitivity calculation, not a change to the original scoring rubric.
4. 3,986 new independently checked route receipts, 32,415 product checks, largest recorded discrepancy 9.97e-14. Local regression: 84 passed, 1 optional torch test skipped, 11 subtests passed. The previous R23 bounded dynamic and full-unitary results and modeled encoded noise results remain intact. No new hardware fault-tolerance, arbitrary 64-qubit simulation, or universal QEC superiority established. Hosted CI is not credited.

## Reproduction

Run `scripts/benchmark_exact_partition_r24.py` over the frozen panel in ranges, then `scripts/refine_adaptive_cuts_r24.py` on those receipts, plus the line-routing and `scripts/benchmark_streamed_memory_r24.py` panels. Full data: `benchmarks/exact_partition_r24/validation.json.gz`; `python scripts/summarize_r24.py` reproduces the score from these receipts. Exact metrics: `benchmarks/exact_partition_r24/summary.json`. Frozen R22 and R23 inputs remain unchanged.

Next: independent held-out families, efficient wide-spin verification, full-unitary depth improvements and real circuit-noise/hardware validation. No promotion of unverified candidates.
