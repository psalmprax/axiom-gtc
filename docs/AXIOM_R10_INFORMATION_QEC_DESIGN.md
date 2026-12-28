# AXIOM R10 — information-directed quantum error-correction circuit design

**Status:** opt-in experimental implementation on the existing rank-exchange 64-data/12-logical CSS code. Neither the existing protected simulator nor the previous language model is replaced. No physical hardware result or competition submission change.

## Design

The R9 finite quantum observation game is transferred to syndrome extraction, not language prediction. The quantum operation measures commuting stabilizers and leaves the encoded logical channel unchanged in the ideal schedule. Classical policy selection consumes only the actual observed bits.

1. Complete bipartite regularization followed by perfect matchings partitions the original check/data interactions into the minimum 15 Z and 17 X CNOT layers. Certificates check all 156 measured Pauli pullbacks and 76 output stabilizer/logical observables for the three-round schedule. The code, logical witnesses and distance do not change.
2. A backwards binary Pauli map gives every modeled single-fault mechanism's observation history and residual Pauli coset. The same schedule can have different information loss under layer permutation. Define the decoding risk for noise profile p as probability mass minus the largest class mass in each history group. The search minimizes the worst ratio across four development profiles; the deterministic decoder minimizes equal-weight normalized mixture risk. This is a finite robust design game, not a proof of globally optimal schedules.
3. Two full rounds always run. After an observed nonzero history h, the controller compares no probe, a complete Z check group, a complete X group, or both. Its objective sums posterior class confusion and a pessimistic penalty for any added follow-up fault, normalized across the four development profiles. It chooses the least-cost observation among ties. For clean operation it does not trigger a third round.
4. Unknown nonzero base histories with no chosen probe may use a bounded, opt-in two-event MAP lookup. The history XOR index enumerates distinct-location mechanism pairs, sums normalized profile-mixture masses by joint class and applies an actual physical Pauli representative. The 100,000 attempted-products cap abstains rather than hiding unresolved cases. No terminal syndrome or logical label enters online correction. The frozen policy measures Z only for 780 histories, both groups for 57, and neither for 10,290. No X-only group was selected; that option remains available.

The entry point is `rank_exchange_information_circuit()` in `axiom_gtc.information_css_schedule`. `execute()` runs physical operations and returns the selected observation and correction; `apply_to_sector()` applies the actual correction gates and optional recovery faults to a compact encoded state. The selected minimum-edge-coloring circuit uses up to 32 ancillas (96 allocated wires including 64 data), not the separate previous 17-ancilla flagged design.

## Matched trials

The fixed two- and three-round arms use the same selected schedule prefix and separately trained first-order observed-only decoders; all arms use the same code, noise distributions, physical Pauli event domains, recovery probabilities, and shared base draws. The three-round schedule comprises 2,109 CNOTs, 108 ticks and 156 readouts. The two-round base comprises 1,406 CNOTs and 72 ticks. Correlated idle-pair error events are explicitly modeled; preparation uses basis-flip events. These are stochastic Pauli faults on ideal Clifford circuits, not calibration data.

The 97 design candidates (base, 32 random permutations and 64 local swaps) preserve all location counts. The selected fixed schedule reduces the worst normalized development single-event loss by 1.15% and the mean ratio by 1.91%. All four unseen fixed-profile first-order losses decrease, but forced uniform distinct two-location pairs do **not** show an improvement (original 23,717/24,000 strict failures versus selected 23,721/24,000); permutation alone is not promoted as a superior higher-order decoder.

### Noisy recovery bounds

For profile p, let P0 be the product of no-event probabilities over base locations. For base mechanism e, its probability with no other base event is P0 times p_location/(1-p_location)/domain_size. Multiply this by the clean survival probability of the actually selected probe and by (1-r)^w, where r is the recovery-gate error rate and w is the selected physical correction weight. For each modeled event, classify whether the physical correction leaves zero syndrome and logical coset. The lower bound sums failing cases in this subchannel. The upper bound adds ALL omitted probability mass, including multiple base faults, noisy probes, and noisy recovery. A fallback absent on every zero/one-event history does not change those bounds. Bounds apply to an initially clean code and one complete cycle. They are mathematical probability bounds evaluated numerically, with independent 70-digit decimal aggregation (maximum discrepancy 1.25e-12).

| Held-out profile | Fixed 3 lower | Adaptive upper | Conservative relative reduction vs fixed 3 |
|---|---:|---:|---:|
| Mixed | 0.0077550168 | 0.0043684267 | 43.67% |
| Uniform low | 0.0002401425 | 0.0001249988 | 47.95% |
| Idle-heavy | 0.0164477923 | 0.0114821552 | 30.19% |
| Gate/readout-heavy | 0.0107110206 | 0.0042496016 | 60.32% |

All four adaptive upper bounds are also below the matched fixed-two lower bounds, reducing modeled strict failure by at least 33.37%–61.24% against that control. Recovery fault probability is 1e-4, except idle-heavy 5e-4. Rates/details are in the receipts, with no numerical claims of formal directed-rounding certificates.

### Fresh full stochastic trajectories (including multi-event and recovery noise)

The 120,000 distinct trials per arm are divided into four profiles and one- and three-cycle panels, with any residual error carried to the next cycle. Each base circuit is sampled from its complete independent location channels; potential probes are independently sampled, then only the selected branch is used. Recovery faults are drawn at actually applied correction sites. Equal-weight pooled counts describe these exact panels, not performance on an arbitrary noise distribution.

| Simulator arm | One-cycle strict failure, 80,000 trials | Three-cycle final strict failure, 40,000 trials |
|---|---:|---:|
| Fixed 2 | 795 (0.99375%) | 663 (1.6575%) |
| Fixed 3 | 839 (1.04875%) | 782 (1.955%) |
| Adaptive probe only | 396 (0.495%) | 317 (0.7925%) |
| Adaptive + bounded pair fallback | 364 (0.455%) | 227 (0.5675%) |

Adaptive plus fallback reduces measured strict failure 56.62%/70.97% relative to the matched fixed-three control, with ~33.08%/33.07% fewer CNOTs. Extraction ticks average about 72.25 instead of 108 per cycle. Recovery gates can increase relative to the fixed-two arm; their noise is included. Per-profile counts, paired discordances and all costs are recorded. The low-error profile has few events; do not infer a statistically precise per-profile stochastic advantage from its counts alone.

The independent forced distinct-location base-pair panel (clean selected probe, noiseless recovery, two seeds of 4096) improved from 8,096/8,192 strict failures to 3,841/8,192 with fallback (52.56% relative reduction). Six cases regressed, so the pair decoder is not uniformly better per individual event. Nearly 47% still fail under this deliberately high-error conditional stress; this is **not** universal two-event fault tolerance. The fallback lookup times are CPU measurements on unique unknown histories only (~15.23 seconds for 5,995 queries total), not physical feedback latency guarantees.

## Independent checks and limitations

- The reverse fault map is compared against actual forward physical extraction on hundreds of single and pair faults, plus complete enumeration and independent pair-MAP replay on a four-data-qubit CSS control.
- Fresh full-noise panels replay 64 physical trajectories per profile/cycle arm through the explicit forward simulator. Additional direct runtime tests verify the frozen 64-data circuit's actual conditional probes and corrections; compact encoded-state tests verify fidelity and physical recovery mask/noise application. Existing R9, phase chart, CSS and frozen-regression tests are preserved.
- Strict failure counts include *any remaining nonzero syndrome or logical coset*, and are not the same as pure logical-error probability after an ideal terminal correction. No ideal cleanup is applied.
- The previous 17-ancilla flagged extraction, optimal higher-order circuit decoders, repeated faults on conditional probes, coherent non-Pauli hardware errors, leakage and physical feedback latency have not been comprehensively compared. The 96-wire resource requirement, classical lookup latency and remaining multi-fault ambiguity require further work. The exact no/one-event bound is not a threshold or a fault-tolerance proof. Arbitrary 64-qubit states are not simulated.

## Reproduction

Run from the repository root:

```sh
PYTHONPATH=src python scripts/benchmark_information_css_schedule_r10.py docs/evidence/axiom-r10-information-schedule/receipt.json
PYTHONPATH=src:scripts python scripts/benchmark_adaptive_information_css_r10.py docs/evidence/axiom-r10-information-schedule
PYTHONPATH=src:scripts python scripts/benchmark_information_pair_fallback_r10.py docs/evidence/axiom-r10-information-schedule
PYTHONPATH=src:scripts python scripts/verify_information_css_r10.py docs/evidence/axiom-r10-information-schedule
PYTHONPATH=src python -m pytest -q tests/test_information_css_schedule_r10.py
```

Receipts: [97-design search](evidence/axiom-r10-information-schedule/receipt.json), [adaptive bounds and stochastic panels](evidence/axiom-r10-information-schedule/adaptive-receipt.json), [pair fallback](evidence/axiom-r10-information-schedule/pair-fallback-receipt.json), [decimal replay](evidence/axiom-r10-information-schedule/decimal-verification.json).

Next benchmark requirement: run the same information-guided probe selection against the frozen prior 17-ancilla flagged schedule and a matched strong order-two decoder, jointly optimizing ancilla width, feedback latency and higher-order ambiguity rather than replacing that baseline on this evidence alone.
