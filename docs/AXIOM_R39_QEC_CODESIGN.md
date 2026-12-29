# R39 — exact geometry search, crossing synthesis, and conditional recovery

R38 is frozen. R39 introduces a new bounded geometry search and a new
observed-only decoder. **No new geometry is promoted:** all tested
shortened-code schedules had real low-weight detector fault witnesses.
The new decoder improves the pooled held-out panel and the IBM arm;
its improvement on AXIOM's R38 arm alone is not statistically
established at the declared sample size.

## 1. Stabilizer geometry

Starting with published IBM BB72 checks, project eight physical
coordinates, four into each Pauli basis. For a Z projection, eliminate
the selected coordinate from all X checks using an anticommuting X pivot,
drop the pivot and puncture the coordinate from all Z checks. X projection
uses the dual rule. Exact rank and commutation checks prove k is preserved
at each step: opposite stabilizer rank cannot drop because a weight-one
stabilizer on the projected coordinate would anticommute with the pivot.
This is a finite construction/search; distance may decrease.

1000 seeded balanced shortenings: 260 passed exact no-logical-weight<=4
on both axes. All 260 subsequently underwent an exact syndrome-join
distance audit through weight six; none achieved >=6 on both axes.
The best resource-ranked geometry (seed 390869) has 64 data/12 logical,
30 X + 30 Z measured checks (26 independent checks per axis), exact
dX=dZ=5, 376 CNOTs/round versus R38's 480 (21.67% reduction).
This is a shortened known code, not a discovery of a new code family.

The joint CP-SAT incidence-coloring model requires all-different times
at each data/ancilla wire and even crossing parity for each X/Z check
pair. Literal schedules independently certify check pullbacks and
identity on stabilizer/logical operators. Ancillas are prepared just
before their first gate and measured immediately after their last gate.
All 24 initial attempts returned valid eight- or nine-CNOT-layer
schedules (10 distinct schedules across eight geometries; solver seeds
did not necessarily yield distinct schedules), **but actual independent
Stim fault auditing found a three- or four-location undetectable logical
witness on every schedule.** No lower-bound claim survives these witnesses.

An independent code-derived expansion enumerated all nontrivial logical
supports through weight six, then constrained dangerous contiguous hook
prefixes/suffixes. Of 12 bounded attempts, 11 returned exact physical
schedules and one UNKNOWN. Several had a detector-distance lower bound
>=5 in one basis, but every accepted coloring retained a <=4 fault
witness in the other. Counterexample-guided search on the best depth-nine
schedule added three clauses forbidding actual witness hook suffix
patterns; its bounded solver returned UNKNOWN. This does not prove
impossibility of a safe schedule, nor establish universal code distance.

All geometry recipes, ranks, distance witnesses, literal schedules,
physical locations, solver status, and negative outcomes are retained.
Neither lower check weight nor lower CNOT count permits promotion when
the actual memory fault-distance floor falls below the R38 floor.

## 2. New decoder, not a new physical circuit

A full-joint BP/path portfolio pilot with >10,000 DEM columns consumed
approximately 0.85s/shot in a small engineering debug and was not
promoted. R39 instead uses three damped sum-product updates on the
*opposite* actually observed detector parities, conditioned only on
these observations. For each physical DEM mechanism, posterior
marginals are approximated from those BP messages. Projected target-axis
probabilities are obtained by XOR aggregation:
p_odd = (1 - product_i (1-2p_i))/2.
This deliberately neglects conditional dependence between individual
mechanisms introduced by the opposite measurements. It is not exact
joint inference.

Target-axis BP proposes a path. If its syndrome is invalid, an exact
least-reliable-first packed GF(2) basis completes the measured target
syndrome. Every returned nonfallback path is checked against the exact
target syndrome; it is not claimed to satisfy a full-joint DEM path
certificate. Twenty to twenty-five BP iterations are bounded. No
hidden truth, ideal terminal syndrome or logical labels are used for
path selection. The new algorithm is applied identically to R38 and
IBM controls, independently of architecture. It is an opt-in research
decoder and leaves production defaults unchanged.

## 3. Fresh physical sampling and outcomes

Both arms are frozen R38 designs: 124 wires (64 data, 12 logical) and
equally fused IBM BB72 144 wires (72 data, 12 logical). R38 uses 1,440
CNOTs, 288 idles, 180 prep/ancilla measurements and 28 extraction ticks
per three rounds; IBM uses 1,296 CNOTs, 432 idles, 216 prep/ancilla
measurements and 25 ticks. Both use noisy final destructive data
readout and the same assumption that boundary measurement/reset can
share one tick; no real hardware duration verified.

Actual Stim physical trajectories use two fixed profiles:

* Uniform: p=.005 for CNOT depolarization, prep, readout and individual idle.
* Heterogeneous/correlated: CNOT .004, prep .002, readout .008,
  individual idle .0015; probability .0003 per neighboring idle-data
  pair for exactly one of XX/YY/ZZ, implemented with mutually exclusive
  CORRELATED_ERROR/ELSE_CORRELATED_ERROR instructions.
  Neighbors use the original 8-wide index-grid convention, not a physical
  connectivity measurement. Correlated sampling is categorical; the
  decoding DEM explicitly approximates disjoint-error mixtures.

The 1,600-shot development panel selected conditional recovery over
frozen R34/R38 bounded split Tesseract (115 failures vs 135 total;
R38 85 vs 94, IBM 30 vs 41). On 8,000 independently seeded holdout
physical shots with identically sampled detector and truth arrays for
both decoders:

| Arm/profile | Split Tesseract | Conditional | Rescued/regressed | Holm-adjusted paired p |
|---|---:|---:|---:|---:|
| R38 uniform | 208/2000 (10.4%) | 200/2000 (10.0%) | 99/91 | .6117 |
| R38 heterogeneous/correlated | 103/2000 (5.15%) | 84/2000 (4.2%) | 53/34 | .1590 |
| IBM uniform | 87/2000 (4.35%) | 65/2000 (3.25%) | 43/21 | .03259 |
| IBM heterogeneous/correlated | 36/2000 (1.8%) | 28/2000 (1.4%) | 21/13 | .45896 |

All 8000 selected conditional paths had valid target syndrome (zero
fallbacks). Exact paired tests use rescued/regressed counts; Holm
corrects the four comparisons. Only the IBM uniform stratum meets
adjusted significance. Pooling distinct profiles and architectures is
exploratory: 434 -> 377 failures (13.13% lower), 216 rescues/159
regressions, paired p=.003772. R38 alone pooled 311 -> 284, p=.11808;
IBM alone pooled 123 -> 93, p=.003189. The R38 uniform baseline's
10.4% versus historical R38's 11.9% is simply a fresh independent
sample on the *same* circuit and decoder, not an R39 architecture gain.
IBM remains substantially better under both matched profiles and both
decoders, while using more wires.

Shared-host decode time (excluding fixed setup): all arms 112.35s
split vs 68.59s conditional (1.64x), R38 79.52s vs 46.36s (1.72x),
IBM 32.84s vs 22.23s (1.48x). The IBM heterogeneous stratum is slightly
slower with conditional (13.34 vs 13.02s). These are measured software
timings, not real-time hardware or universal superiority. No physical
logical gates, hardware preparation or recovery pulses, threshold
measurement, or correlated-channel detector-distance certificate was
established; the prior uniform-noise R38 finite floor remains frozen.

## 4. Reproduction and evidence

Use existing pinned optional QEC requirements plus
`ortools==9.14.6206` for schedule search. From repo root:

```bash
export PYTHONPATH=src:scripts
python scripts/search_r39_css_geometry.py --out docs/evidence/axiom-r39-codesign/geometry-search.json
python scripts/search_r39_strong_distance.py --geometry docs/evidence/axiom-r39-codesign/geometry-search.json --out docs/evidence/axiom-r39-codesign/strong-distance.json
python scripts/search_r39_crossing_schedule.py --geometry docs/evidence/axiom-r39-codesign/geometry-search.json --out docs/evidence/axiom-r39-codesign/schedule-0-4.json --start 0 --stop 4
python scripts/search_r39_crossing_schedule.py --geometry docs/evidence/axiom-r39-codesign/geometry-search.json --out docs/evidence/axiom-r39-codesign/schedule-4-8.json --start 4 --stop 8
python scripts/search_r39_hook_schedule.py --geometry docs/evidence/axiom-r39-codesign/geometry-search.json --out docs/evidence/axiom-r39-codesign/hook-schedules.json
python scripts/search_r39_feedback.py --geometry docs/evidence/axiom-r39-codesign/geometry-search.json --hook docs/evidence/axiom-r39-codesign/hook-schedules.json --out docs/evidence/axiom-r39-codesign/feedback-schedules.json
python scripts/benchmark_r39_noise.py --out docs/evidence/axiom-r39-codesign --phase dev
python scripts/benchmark_r39_conditional.py --out docs/evidence/axiom-r39-codesign --phase dev
python scripts/benchmark_r39_noise.py --out docs/evidence/axiom-r39-codesign --phase holdout
python scripts/benchmark_r39_conditional.py --out docs/evidence/axiom-r39-codesign --phase holdout
python scripts/verify_r39_noise.py --out docs/evidence/axiom-r39-codesign
python -m pytest -q tests/test_r39_codesign.py tests/test_r38_steady_memory.py tests/test_r38_detector_order.py
```

19 focused tests passed. All twelve saved physical rows (9,600 shots)
were independently regenerated bit-for-bit from pinned Stim seeds;
both decoder prediction arrays, hashes and failure counts were
verified. Negative controls, exact physical fault witnesses and
all raw compact samples are committed. No historical R38 artifact,
runtime default, master branch, or competition submission changed.
