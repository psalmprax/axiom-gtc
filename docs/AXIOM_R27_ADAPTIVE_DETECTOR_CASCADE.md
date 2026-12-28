# R27 — Adaptive detector-path cascade and conditional observation likelihood

R18 fixed CSS code, schedule, and native portfolio remain unchanged. The new decoder is opt-in. It addresses the independent-verification finding that the native portfolio was slower than bounded Tesseract but more accurate on the 64-data candidate at high noise. It does not claim exact maximum likelihood, universal superiority, real quantum hardware, or fault tolerance of arbitrary logical gates.

## Method

The physical extraction provides both stabilizer histories, but final destructive measurement remains single-basis. The split detector view is the exact projection of the joint detector history; inconsistent input is rejected. Each candidate path is checked against the observed split syndrome.

1. Compute the first two existing R18 BP+OSD candidates. Derive conditional opposite-basis bit marginals per split error column from the actual physical fault alternatives, and run a separately reweighted split decoder. If both initial candidates and the conditional candidate agree on the logical correction, with the documented convergence/same-path condition, accept early. Otherwise run the remaining two R18 configurations.
2. The fast mode chooses among the valid native and conditionally reweighted paths by independent-column likelihood mass.
3. The accurate mode also searches bounded one- and two-column XOR substitutions. Every proposed replacement has exactly the same detector parity as the removed set; all surviving candidates have the original syndrome. A bounded LRU cache holds only low-cost alternatives for queried targets, not a quadratic pair table. The likelihood incorporates a fixed 0.25 weight for the predicted opposite-basis detector parity negative log likelihood. Those XOR marginals are a surrogate, not an exact categorical posterior; correlations and multi-fault events may violate the approximation.

The development panel uses archived independent Stim data (1,080 samples, six geometry/basis strata) to fix a policy before drawing entirely new shots. Fast-only low-order refiner was rejected in a preliminary 40-shot pilot (five vs four failures). On the complete development panel the old portfolio had 94 failures, adaptive conditional accurate variant 77, fast variant 84. The simulated cascade path timings are development evidence only; fresh tests measure actual sequential runtime, alternating decoder order on every shot.

## Fresh held-out actual decoder performance

Each row uses identical fresh physical Stim detector events and terminal logical truth across decoders. Truth is never supplied to decoding.

| Frozen circuit / rate | Shots | Old R18 portfolio | Accurate cascade | Fast cascade |
|---|---:|---:|---:|---:|
| R18 cross2, .002 | 1000 | 1 | 0 | 0 |
| R18 cross2, .005 | 440 | 36 | 31 | 33 |
| R17 original, .005 | 440 | 45 | 42 | 42 |
| BB72 native, .005 | 440 | 18 | 11 | 17 |
| High-rate total | 1320 | 99 | 84 | 92 |

The high-rate accurate policy reduces observed block failures 15.15% (16 rescued, one regressed). Descriptive exact paired two-sided p=0.00027466 across these fixed strata; not an unrestricted population theorem. Fast policy reduces failures 7.07% (seven rescued, none regressed, descriptive p=.015625).

| Aggregate latency | Old | Accurate | Fast |
|---|---:|---:|---:|
| High-rate decoding only, seconds | 195.67 | 181.22 | 165.72 |
| High-rate setup, seconds | 3.78 | 11.00 | 11.22 |
| Low-rate decoding only, seconds | 35.99 | 14.27 | 13.56 |
| Low-rate setup, seconds | 1.37 | 4.07 | 3.70 |

On this host the accurate high-rate decoder is 7.4% faster in decoding alone (3.6% including setup), and the fast policy 15.3% faster (11.3% including setup). Low-rate decoding is about 60% faster, or 51% faster including setup for accurate mode. Low-rate sample has only one baseline failure, so statistical superiority is not established by that row. Zero invalid syndromes were observed. Setup and bounded memory/cache costs are explicit. BB72 remains the stronger high-rate reference despite higher wire count; R18 is not a universal circuit winner.

## Geometry screening

All eight frozen valid cross-order finalists (two 64-data/12-logical geometries, four orders each, 128 total wires, 512 CX per round, 10 ticks) were scored with the fixed accurate policy on 200 fresh development shots per arm. The best development count, shear8 cross3, was 14/200 versus cross2 15/200, a weak selection signal. An independent finite collision audit checked 990,528 distinct signature pairs per memory axis, no conflicting logical labels, giving detector-fault-distance lower bound five for the specified three-round cross3 memory experiment. Independent 640-shot holdout per arm: cross3 44 failures (6.88%), cross2 45 (7.03%), BB72 25 (3.91%). Cross3/cross2 confidence intervals overlap; no strict superiority was established. Keep cross2 as the frozen incumbent; cross3 is a verified alternative, not a promoted code. BB72 remains stronger at high noise and uses 144 rather than 128 wires.

## Limitations and reproduction

No real hardware noise, coherent error channel, logical-gate FT or arbitrary 64-qubit full-unitary proof. All main samples use the existing independent Stim fixed-circuit memory model and noisy final data readout with same per-location rates; no correlated idle channel in this experiment. For a zero split syndrome the decoder returns zero, preserving R18 behavior; undetectable logical faults remain possible. Likelihood is approximate; if no valid path remains it refuses, rather than invent a correction. The optional LDPC dependency and explicit candidate/iteration/cache/resource bounds are kept. Other geometries and hardware topologies require fresh tests.

Reproduce with scripts/benchmark_adaptive_portfolio_r27.py (archived development), scripts/benchmark_adaptive_runtime_r27.py (fresh), scripts/benchmark_geometry_r27.py and scripts/summarize_decoder_cascade_r27.py. Evidence includes exact fresh packed detector and logical arrays and verified SHA-256 digests, frozen development results, negative pilot, and tests. The R26 compiler score is not changed by this QEC work.

Combined final integration regression: 108 passed, 1 optional torch skip, 14 subtests passed. The kernel native agent independently ran 52 native CSR tests and 3 receipt tests, plus native C++ contract and old-library compatibility.
