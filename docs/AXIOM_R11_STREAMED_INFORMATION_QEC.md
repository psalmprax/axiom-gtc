# AXIOM R11 — streamed information-directed quantum error correction

**Scope:** opt-in research on the same rank-exchange 64-data/12-logical CSS code as R10 and the older flagged circuit. No physical hardware result, fault-tolerance threshold, arbitrary-state simulation, or universal QEC superiority is established. R10 and the previous flagged circuit remain available unchanged.

## 1. Design and genuine comparison control

Recovered the actual 17-ancilla flagged circuit from APEDP stage commit [3725660](https://github.com/psalmprax/science/commit/3725660) in `docs/evidence/checkpoints/AXIOM-R7-QEC-independent-evidence.zip`, member `AXIOM-QEC-R7/r7-flags/results/selected-parallel-17ancilla.json`. Its raw SHA-256 is `bd6df7b2b49d3d1ea1e26e03200421bff6b8c9ba191eabaa1c78957b7d3ee4ba` (the archived R9 witness cites the same hash); its archive SHA-256 is `a16933704e5afd6dbfb04d05a251034ebcd71ee288893b8836896249de8db20f`. Code masks and logical witnesses exactly match the rank-exchange code in GTC. Actual ideal measurement and output logical-channel pullbacks validate. The original controller uses 17 allocated ancillas, 96 base ticks, 707 base CNOTs, 54 actual readouts (52 checks and two flags), and a conditional 82-tick, 703-CNOT full follow-up. Both its frozen recovery map and a stronger matched 0/1/2-mechanism observed-only MAP decoder are tested. The archived R9 radius-two candidate was not promoted and its full correction table is not included in the published archive; do not identify our new MAP comparison with that radius-two objective.

R11 introduces:
- **Streamed ancilla lifetimes:** a check retains its ancilla through all its CNOTs and measurement, then that ancilla can be reused on a later tick. Same-axis checks are dynamically matched to data qubits. Opposite axes are measured in separate groups; correction is based only on the physical readouts.
- **Information-directed partial probes:** not only the two complete axes, but also each individual check (52 candidate single-check measurements). Select informative checks using posterior class-confusion risk, four development noise profiles, and a pessimistic extra-fault penalty.
- **Higher-order branch-aware inference:** the same bounded order-two likelihood decoder is applied to R7, R10 and R11. It includes base/base and base/actual-follow-up pairs, exact multiplicity subtraction for same physical location, and equal prior mixing over the development profiles. Compressing mechanisms by observation, coset and channel preserves class masses while giving a valid deterministic physical representative (not necessarily minimum-weight over all pairs). No hidden terminal syndrome or logical label enters online selection. The budget counts up to 250,000 compressed bucket products; fallback is explicit. No-fault history is safe to decode as identity when its mixture probability exceeds half.
- **Rejected candidates retained:** ten initial width/round designs plus 18 axis-order/dark-history sentinel designs. Additional always-on sentinel measurements did not improve the selected development objective; the 17-ancilla X-then-Z order did. Selection was on development profiles, before stochastic holdout. The 20-ancilla broader Pareto alternative is also frozen.

The entry point is `axiom_gtc.streamed_information_qec.rank_exchange_streamed_circuit(width=13|17|20, order2=True)`. `execute()` runs physical conditional extraction and returns the correction, `apply_to_sector()` executes actual physical Pauli correction gates and optional noise. The base circuit and all candidates pass exact Pauli pullback verification. The data/logical code and its distances are unchanged.

## 2. Measured resource/reliability frontier

Fresh 72,000 trials per arm: four held-out profiles, 12,000 single-cycle and 6,000 three-cycle trials each. All trials use independent categorical stochastic Pauli faults on explicit ideal Clifford circuits, prep basis-flip events, correlated idle-pair faults, actual noisy recovery, and carry the residual frame across cycles. Same seeds and rates, not identical physical fault locations between different schedules. Strict failure includes **any remaining syndrome or logical coset**; no ideal terminal correction.

| Circuit / decoder | Ancillas (total wires) | Mean CNOTs/cycle (one-cycle panel) | Mean ticks/cycle | Strict one-cycle failures / 48,000 | Strict final three-cycle failures / 24,000 |
|---|---:|---:|---:|---:|---:|
| Flag17 frozen recovery | 17 (81) | 712.98 | 96.70 | 1,253 (2.6104%) | 1,318 (5.4917%) |
| Flag17 with matched MAP2 | 17 (81) | 712.98 | 96.70 | 769 (1.6021%) | 464 (1.9333%) |
| R10 frozen adaptive + fallback | 32 (96) | 1,411.36 | 72.25 | 211 (0.4396%) | 156 (0.6500%) |
| R10 with matched MAP2 | 32 (96) | 1,411.36 | 72.25 | 207 (0.43125%) | 149 (0.6208%) |
| R11 stream13 + MAP2 | 13 (77) | 710.27 | 78.88 | 451 (0.9396%) | 271 (1.1292%) |
| R11 stream17 + MAP2 | 17 (81) | 708.62 | 65.67 | 384 (0.8000%) | 216 (0.9000%) |
| R11 stream20 + MAP2 | 20 (84) | 707.73 | 47.38 | 232 (0.4833%) | 152 (0.6333%) |

At the **same 17 ancillas**, R11 reduces strict failures by 50.07% (single cycle) and 53.45% (three cycles) compared with Flag17 equipped with the same stronger decoder, and consumes 32.1% fewer extraction ticks. R11-13 uses 59.38% fewer ancillas and 49.67% fewer CNOTs than R10 but has a higher failure rate. R11-20 uses 37.5% fewer ancillas, 49.85% fewer CNOTs and 34.42% fewer ticks than R10-MAP2; its measured failure is slightly higher, so this is a resource/reliability Pareto alternative, not a proven reliability replacement. R10 remains the lower-error control.

### Independent first-order mathematical comparison

Aggregated exact no/one-base-fault probabilities and clean conditional probe survival in 60-digit decimal arithmetic. For any decoder receiving only actual observed history, posterior best-class selection gives a lower bound on failure mass on this subchannel. This lower bound does not require the prior decoder to be weak. The candidate upper bound uses the frozen first-order table (not the MAP2 result), includes actual recovery-gate noise, and assumes **all omitted mass may fail**. These bounds apply to one cycle starting in a clean encoded state.

| Held-out profile | Flag17 lower, any observed-only decoder on its frozen schedule/trigger | R11-20 upper | Conservative improvement |
|---|---:|---:|---:|
| Mixed | 0.0155074548 | 0.0049473153 | 68.10% |
| Uniform low | 0.0005615026 | 0.0001532133 | 72.71% |
| Idle-heavy | 0.0357464537 | 0.0125566998 | 64.87% |
| Gate/readout-heavy | 0.0037131806 | 0.0034516613 | 7.04% |

Widths 13 and 17 also have strictly lower upper bounds than that prior lower on the first three profiles. The fourth profile overlaps. These are mathematical bounds for the specified simulated channel and fixed observation/trigger strategy, not hardware results. Decimal aggregation independently recomputes the quotient class from physical masks.

### Forced two-event stress panel

Two independent seeds, 1,024 distinct-location base/base pairs and 512 base/actually-triggered-follow-up pairs per arm. The latter is conditional on a different trigger exposure for each design and is not an unconditional channel comparison. No recovery noise in this intentionally forced panel; direct actual forward propagation checked a subset. The strong MAP and the previous frozen map are separate arms.

| Circuit / decoder | Base/base strict failures | Base/follow strict failures |
|---|---:|---:|
| Flag17 frozen | 1,022/1,024 | 510/512 |
| Flag17 MAP2 | 649/1,024 | 249/512 |
| R10 frozen | 487/1,024 | 508/512 |
| R10 MAP2 | 423/1,024 | 386/512 |
| R11-13 MAP2 | 639/1,024 | 409/512 |
| R11-17 MAP2 | 695/1,024 | 459/512 |
| R11-20 MAP2 | 600/1,024 | 405/512 |

This is the principal remaining limitation. Flag17's strong decoder performs better for forced cross-stage pairs, and R10-MAP2 is strongest on the uniform base/base panel. R11's higher-order conditional probe ambiguity remains unsolved; do not claim full two-fault tolerance. Zero-syndrome logical residuals are separately reported; pooled strict failure is not pure logical-failure probability.

## 3. Verification and reproduction

47 regression tests and 10 subtests passed. The new small-code tests independently enumerate base/base and base/follow MAP likelihoods, verify exact bucket multiplicities, establish valid distinct-location representatives, test ancilla exhaustion/lifetimes and actual measurement pullbacks for all widths, compare reverse event signatures to forward propagation, and physically apply correction masks. Large benchmark panels perform direct explicit forward replays for 16 trajectories per profile/cycle arm, plus forced-pair and compact encoded-state checks. All old R10 and R9 tests remain unchanged.

From repository root, extract the exact prior schedule from the pinned APEDP archive (verify raw SHA above). Then run:

```sh
export PYTHONPATH=src:scripts
python scripts/benchmark_streamed_qec_r11.py docs/evidence/axiom-r11-streamed-qec/search.json /path/to/selected-parallel-17ancilla.json
python scripts/search_sentinel_qec_r11.py docs/evidence/axiom-r11-streamed-qec
python scripts/compare_streamed_qec_r11.py docs/evidence/axiom-r11-streamed-qec /path/to/selected-parallel-17ancilla.json
python scripts/verify_streamed_qec_r11.py docs/evidence/axiom-r11-streamed-qec /path/to/selected-parallel-17ancilla.json
PYTHONPATH=src python -m pytest -q tests/test_streamed_information_qec_r11.py
```

The comparison script supports `--only ARM` to reproduce the seven separately recorded arm receipts. See [summary](evidence/axiom-r11-streamed-qec/summary.json), [search](evidence/axiom-r11-streamed-qec/search.json), [sentinel search](evidence/axiom-r11-streamed-qec/sentinel-search.json) and [independent probability bounds](evidence/axiom-r11-streamed-qec/independent-bounds.json).

Next target: redesign the conditional probe so it distinguishes dangerous *base+follow-up* pairs, while preserving the half-CNOT resource saving; compare adaptive flags, branch-dependent posteriors, and actual fault containment without terminal oracle. Coherent hardware noise, leakage, classical feedback latency, and experimental validation remain outside this benchmark.
