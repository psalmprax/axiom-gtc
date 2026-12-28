# AXIOM R16 — joint sparse code geometry, syndrome redundancy and spacetime decoding

**Status:** opt-in research at fixed 64 allocated data-qubit / 12 logical-qubit capacity. The original R15 architecture remains available. The tested candidates trade check sparsity, distance, physical extraction depth and observed-only recovery; none is declared a universal quantum advantage or hardware fault-tolerance threshold.

## 1. Code discovery

Instead of preserving the R6 rank-exchange code and only changing its recovery circuit, R16 searches a different sparse CSS construction. For a finite abelian translation group G = Z_l × Z_m, define the binary convolution/translation matrices A and B from sparse polynomials in the group algebra. Construct

- H_X = [A | B]
- H_Z = [B^T | A^T].

The translation matrices commute, so H_X H_Z^T = AB + BA = 0 over GF(2). Independent low-weight generating rows are selected. Kernel quotients give logical X and Z bases, and the pairing matrix is inverted to construct explicitly anticommuting logical witness pairs. Every admitted code is validated by the existing independent CSS/logical constructor. Pair-XOR basis exchange is admitted only if it preserves the entire stabilizer span.

The deterministic search drew **24,200** polynomial pairs over 11 group geometries and two factorization styles (random sparse terms and shared convolution factors). 476 met the rank target, 472 distinct stabilizer spaces survived deduplication, and **167** had no nontrivial logical word through weight four in either axis. 44 finalists received deeper exhaustive distance checks; eight candidates received actual development-profile circuit evaluation (three measurement order/seed variants per candidate). Training noise and exact distance/resource criteria selected three different Pareto recipes, before the held-out stochastic panels.

The low-weight distance proof uses the identity that every weight <=2h error can be decomposed into two weight <=h errors. Group by opposite-check syndrome and compare equal-syndrome masks modulo the stabilizer span. Absence of a nontrivial difference proves no logical word through that weight. A second odd-weight join resolves the exact distance when a collision is found. The extended independent audit exhausts weight <=8 (up to 679,121 masks in a half-weight-four enumeration), verifies explicit logical witnesses and retains a lower bound when no collision exists.

| Geometry | Active coordinates plus fixed spectators | Certified X distance | Certified Z distance | Base CNOTs | Base ticks |
|---|---:|---:|---:|---:|---:|
| R15 rank-exchange (control) | 64 + 0 | >=9 (audit cap 8) | 7 | 703 | 47 |
| R16 risk-selected cyclic31 | 62 + 2 | 6 | 6 | 402 | 40 |
| R16 full64 cyclic32 | 64 + 0 | 6 | 6 | 536 | 48 |
| R16 distance-selected 4×8 | 64 + 0 | **8** | **8** | 624 | 57 |

The new exact **[[64,12,8]] CSS candidate** has higher minimum certified distance than the R15 control's minimum 7 and 11.24% fewer base CNOTs. The R15 asymmetric X distance remains at least nine. The distance-eight candidate is not faster in ticks and loses the subsequent full noisy reliability comparison. The resource-efficient cyclic31 design explicitly has 62 group-algebra coordinates and two fixed-state spectators, both still physically measured and exposed to the noise model; it does not encode 64 active group coordinates. Its minimum distance is six, below the R15 baseline. Source group parameters, full generator/logical masks and distance witnesses are in the receipts.

## 2. Joint syndrome design

The sparse code is co-designed with actual streamed extraction, observed-only adaptive probes, and stateful decoding rather than ranked only by code distance.

- Physical redundant stabilizer product probes are synthesized from actual check-space combinations. They measure a stabilizer parity coherently, not an inaccessible terminal syndrome. The 24-candidate extra parity portfolio was a conditional-probe challenger, but produces no measured strict-failure advantage in the full holdout.
- More effective: measure selected redundant low-weight checks as part of the base. The balanced eight-extra-check candidate measures four additional X and four additional Z stabilizers without increasing base ticks (40), raising base CNOTs from 402 to 468. These checks cover 48 of the 52 independent syndrome bits in their classical parity signatures (22 distinct nonzero signatures); no assertion of universal single-readout-error correction is made.
- The observed extra bits are actual measured outputs. A verified GF(2) coefficient map converts a hypothetical incoming residual syndrome to all physical readout coordinates. The extended R13 filter independently checks all 128 physical Pauli input basis responses, and translates hypotheses through this response rather than pretending extra bits are hidden terminal information. Its default response for R13/R15 is unchanged.
- The redundant design's worst normalized development single-event upper bound is 0.8931 relative to the sparse risk-selected reference (10.69% reduction). This is not a reduction against R15; all eight row choices are selected before full noisy holdout. Other targeted and tail redundancy variants and negative results are preserved.
- Every compared sparse arm uses the same observed-only R12 branch-aware and R13 stateful128 decoder and R15 selective heralded verification on active basis single-check probes. Extra product probes in the rich arm are plain measurements, not claimed fault-contained. The effective retry-path model continues its explicit higher-order approximation; stochastic trials execute actual physical branches.

An executable opt-in entry point is `axiom_gtc.sparse_geometry_qec.sparse_geometry_spacetime_circuit(recipe="redundant")`, with alternative frozen recipes `risk`, `full64` and `distance`. It reconstructs the source group-algebra code and independently validates the fixed code/check budget. It returns an actual stateful physical extraction/recovery circuit with `reset()`, `execute()`, and `apply_to_sector()`. It does not replace the R15 default.

## 3. Fresh full stochastic circuit comparison

Six arms, each 14,000 trajectories (8,000 three-cycle and 6,000 eight-cycle) across four held-out noise profiles: **84,000 trajectories** in total. Every actually executed base, probe, confirmation and physical recovery location receives its modeled independent categorical noise; actual heralded rejection and retry are followed. Residuals are carried across cycles. Potential noise seeds are matched, but different physical circuits have different location supports. No terminal oracle or ideal cleanup is applied. Strict failure counts include any remaining syndrome or logical class, not pure logical failure alone.

| Architecture | Final strict failures after three cycles / 8,000 | After eight cycles / 6,000 | Mean CNOTs per cycle (eight-cycle) | Mean ticks per cycle (eight-cycle) | Eight-cycle zero-syndrome logical failures |
|---|---:|---:|---:|---:|---:|
| R15 | 48 | 43 | 717.455 | 48.052 | 0 |
| Sparse risk-selected | 45 | 49 | 408.946 | 40.748 | 0 |
| Sparse full64 | 59 | 53 | 546.682 | 49.028 | 1 |
| Sparse distance-eight | 67 | 62 | 639.107 | 58.463 | 0 |
| Sparse rich conditional probes | 45 | 49 | 408.944 | 40.747 | 0 |
| **Sparse + eight redundant checks** | **44** | **41** | **474.435** | **40.692** | **0** |

The redundancy candidate reduces measured CNOTs/cycle by **33.87%** and ticks by **15.31%** against R15. The observed pooled strict-failure count is slightly lower in both panels; the eight-cycle aggregate cycle-failure count is identical (261). These small differences do not establish statistical superiority or equivalence, but constitute a concrete resource/reliability frontier on the tested circuit-noise model. The sparse reference without redundancy uses 43.00% fewer CNOTs but leaves more eight-cycle strict failures. The full64 and distance-eight candidates do not win the actual noisy comparison.

### Raw single-fault propagation

The risk-selected 402-CNOT base has 12,626 ordinary modeled mechanism alternatives, with 2,200 outside radius one and 1,400 outside radius two, versus R15's 17,570 ordinary, 4,584 and 3,752 respectively. All modeled correlated idle-pair mechanism residuals stay within radius two in both. The redundant 468-CNOT base has 13,431 ordinary mechanisms, 2,564 outside radius one and 1,628 outside radius two. This is a raw base circuit census; the prior R15 selective probe containment certificate is not a proof of containment of an arbitrary new base round.

### Ideal code-capacity tradeoff (not circuit-noise)

Under independently generated fixed-weight physical Pauli errors and an ideal-syndrome minimum-weight decoder capped at radius three per axis, all arms correct the 8,192 matched weight-two cases. The distance-six risk code has 37/8,192 logical errors under forced weight three, versus 0 for R15 and the distance-eight candidate. The distance-eight candidate had no logical errors on the sampled weight-four panel, versus 76 for R15, but 3,131/8,192 strict failures due to the capped decoder; this is not proof of correction of all weight-four errors. Additional iid depolarizing data-only panels at 0.005, 0.01 and 0.02 rates are recorded. The lower-distance resource candidate is not appropriate for applications that require the old distance-seven guarantee.

## 4. Verification

The full regression panel passed 73 tests and 10 subtests. The additional frozen sparse-redundant entry-point test verifies actual no-fault physical extraction and observed-only filter on the new geometry. Small-code independent exhaustive distance checks, finite group multiplication/transpose, stabilizer/logical pairing, canonical syndrome coefficient mapping, actual redundant measurement pullbacks for all physical input basis directions and reverse/forward event replay are covered. Compact 12-logical-state recovery is checked on actual physical extraction/Pauli correction samples for all benchmarked codes. No hardware run or competition submission change.

Reproduction:

```sh
export PYTHONPATH=src:scripts
python scripts/search_sparse_geometry_r16.py docs/evidence/axiom-r16-sparse-code
python scripts/search_redundant_r16.py docs/evidence/axiom-r16-sparse-code
python scripts/audit_sparse_distance_r16.py docs/evidence/axiom-r16-sparse-code
for ARM in r15 risk full64 distance risk_rich risk_redundant; do
  python scripts/benchmark_sparse_geometry_r16.py docs/evidence/axiom-r16-sparse-code "$ARM"
done
PYTHONPATH=src python -m pytest -q tests/test_sparse_geometry_qec_r16.py
```

Receipts: [group-algebra search and full generator masks](evidence/axiom-r16-sparse-code/search.json), [extended distance certificate](evidence/axiom-r16-sparse-code/distance-audit.json), [redundant check search](evidence/axiom-r16-sparse-code/redundant-search.json), [R15 control](evidence/axiom-r16-sparse-code/r15.json), [redundant sparse candidate](evidence/axiom-r16-sparse-code/risk_redundant.json), [distance-eight code](evidence/axiom-r16-sparse-code/distance.json). Negative controls and ideal-code-capacity stress panels are also retained.

**Next priority:** preserve the distance-eight code's mathematical advantage while redesigning its physical extraction and redundant readout to beat the lower-distance resource candidate. Stronger independent noisy circuit and higher-order stateful decoders, measurements on real hardware, and threshold/capacity scaling are still outstanding.
