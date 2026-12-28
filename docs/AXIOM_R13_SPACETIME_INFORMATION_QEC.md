# AXIOM R13 — spacetime residual-coset recovery

**Status:** opt-in research on the same 64-data/12-logical rank-exchange CSS code and R12 adaptive-confirmation circuit. The frozen physical architecture still uses 20 ancillas (84 allocated wires), with 703 CNOTs/47 ticks on its no-probe base path. This is a classical simulation of explicit stochastic Pauli extraction faults, not hardware fault tolerance or an arbitrary quantum-state simulator.

## 1. Addressing the final-stage obstruction

The R12 final-confirmation collision witness has identical measured history for two distinct physical fault mechanisms with different final syndrome. No correction chosen from that history alone can exactly restore both. Instead of assuming that every cycle starts from a clean frame, R13 retains its residual-coset posterior across physical recovery cycles.

- The retained state contains joint syndrome/logical **hypotheses**, their probabilities and physical Pauli representatives, not the actual hidden error. Observations from a new cycle translate by each hypothesized incoming syndrome. The actual probe and confirmation branches remain fixed by the actual observed readouts; a shifted hypothetical history cannot re-trigger a different physical circuit.
- The clean-incoming hypothesis retains the R12 bounded order-two subchannel. Nonzero incoming hypotheses model zero/one new extraction faults on base, first probe and actual confirmation, including probe-only and confirmation-only mechanisms when a prior residual triggers measurement. Recovery updates explicitly model zero/one physical-gate fault at the modeled rate 1e-4.
- The filter normalizes only over admitted modeled paths and prunes to a bounded posterior beam. It records conditional discarded model mass, cache statistics and model misses; a miss explicitly falls back to the R12 observed-only decoder. This number is **not** a bound on all omitted physical probability. Higher-order new faults on already dirty inputs, prior mismatch and pruning remain limitations.
- The syndrome reservoir is a targeted alternative: widen from 128 to at most 2,048 hypotheses only after an actual confirmation branch, preserving representatives of distinct measurable residual syndromes before redundant within-syndrome hypotheses. An optional belief-directed extra-probe variant is also evaluated separately. No architecture default is changed.

The entry point is `axiom_gtc.spacetime_information_qec.rank_exchange_spacetime_circuit(beam=128)`; `syndrome_reservoir=True` selects the targeted wider variant, and `belief_probe=True` selects the experimental extra-probe variant. Call `reset()` for an independent encoded preparation; successive calls to `execute()` or `apply_to_sector()` retain the posterior. `apply_to_sector()` applies actual physical Pauli corrections and specified recovery noise. No perfect terminal syndrome is supplied to the filter.

The exact R12 witness is physically replayed through the next clean extraction cycle, restoring both cases. The frozen R12 decoder can also restore those particular two cases; this witness alone is not evidence that memory is superior.

## 2. Matched forced base + final-confirmation pair, then actual recovery cycles

Two independent seeds, 1,024 forced pairs per row. All arms use the same physical base and final-confirmation mechanism draws, with clean first probe. Initially 502/1,024 cases remain nonzero after recovery. Then run one and two additional actual physical extraction/recovery cycles, either clean or with the specified holdout noise and recovery gate noise. The residual is carried to the next cycle, not removed by an oracle. A static-prior control uses the same likelihood model but resets subsequent beliefs to the generic silent-history posterior rather than retaining each actual trajectory.

| Noise on later cycles | Decoder | Remaining strict failures after next cycle / 1,024 | After second later cycle / 1,024 |
|---|---|---:|---:|
| Clean | R12 stateless | 25 | 22 |
| Clean | Static128 | 24 | 19 |
| Clean | Stateful128 | 6 | 6 |
| Clean | Stateful512 | 4 | 4 |
| Mixed | R12 stateless | 29 | 27 |
| Mixed | Static128 | 28 | 23 |
| Mixed | Stateful128 | 10 | 10 |
| Mixed | Stateful512 | 8 | 8 |
| Idle-heavy | R12 stateless | 43 | 45 |
| Idle-heavy | Static128 | 42 | 42 |
| Idle-heavy | Stateful128 | 25 | 26 |
| Idle-heavy | Stateful512 | 23 | 24 |

Stateful512 reduces failures relative to R12 after the next cycle by **84.0%, 72.41% and 46.51%** respectively. The static control's small improvement demonstrates that simply using an incoming-error model is not sufficient to reproduce the trajectory-memory gain. The extra belief-directed probe variant yielded 6, 9 and 19 failures after the next cycle on these panels, at increased probe exposure; it does not replace the ordinary stateful control.

### Fresh independent reservoir challenge

No selection of individual favorable events: a completely new pair panel, two fresh seeds of 256 per later-noise condition, on the same actual R12 branch structure. The candidate reservoir is wider only following real confirmation, with 128 otherwise.

| Later-cycle noise | Decoder | Initial failures / 512 | After next cycle / 512 | After two later cycles / 512 |
|---|---|---:|---:|---:|
| Clean | R12 | 240 | 22 | 16 |
| Clean | Stateful128 | 240 | 7 | 7 |
| Clean | **128/2048 syndrome reservoir** | 240 | **0** | **0** |
| Idle-heavy | R12 | 240 | 32 | 25 |
| Idle-heavy | Stateful128 | 240 | 18 | 13 |
| Idle-heavy | **128/2048 syndrome reservoir** | 240 | **10** | **6** |

On the clean panel the reservoir restored all 512 cases after the next actual syndrome cycle, including every one of the 240 initially failed cases. This is a finite conditional stress panel, **not** universal two-fault tolerance or a claim that the error rate is zero. In the idle-heavy panel the reservoir reduced observed next-cycle strict failure 68.75% (32→10), and two-cycle final strict failure 76% (25→6). All class decisions were observed-only.

## 3. Full noisy repeated-cycle guard

Fresh full categorical stochastic faults per location, correlated idle-pair faults, actual noisy Pauli recovery, four independent held-out noise profiles. Four complete arms, 20,000 trajectories each (12,000 three-cycle, 8,000 eight-cycle, thus 80,000 trajectories total). Different corrections may cause trajectories to diverge physically, but base/probe potential noise seeds are matched.

| Arm | Three-cycle final strict failure / 12,000 | Eight-cycle final strict failure / 8,000 | Eight-cycle aggregate cycle failures | Mean CNOTs/cycle in eight-cycle panel |
|---|---:|---:|---:|---:|
| R12 | 60 (0.5000%) | 65 (0.8125%) | 419 | 716.811 |
| Static128 | 60 (0.5000%) | 63 (0.7875%) | 414 | 716.850 |
| Stateful128 | 58 (0.4833%) | 59 (0.7375%) | 388 | 716.822 |
| Stateful512 | 58 (0.4833%) | 59 (0.7375%) | 388 | 716.822 |

Stateful128 matches 512 on these pooled full-noise panels, at smaller beam size. The observed final-count reductions are small (2 and 6) and **not a statistically established universal noisy reliability advantage**. Extraction width and mean CNOT count are effectively unchanged; recovery gate count is slightly higher. The strict metric counts any remaining nonzero syndrome or logical class, not logical failure alone. These results validate an opt-in candidate and preserve the R12 baseline.

## 4. Information-theoretic finite collision audit

A separate exact quotient census checked 17 predeclared groups: eight largest base-history/clean-first-probe groups, eight fixed-seed random groups and the original witness group. All actual final-confirmation single-fault alternatives are combined with the base mechanisms in those groups. Across **11,017,897 distinct physical pair alternatives** in these selected branches, the census finds 14,807 strict observation-ambiguous groups before the next clean syndrome observation. After partitioning by terminal syndrome, there are **zero same-observation, same-terminal, different-logical groups** in this selected panel.

This calculation uses residual classes only offline to audit identifiability. The actual decoder never receives them. It is not complete across all 64-data circuits, all branches or higher-order faults; it establishes why a later clean physical syndrome cycle can resolve the selected final-stage ambiguities, not a general threshold or proof of physical fault tolerance.

## 5. Classical overhead

A matched 64-case CPU replay includes the actual forced pair, two clean physical cycles, and direct forward checks. Separate processes ran in a shared environment, so timings are indicative, not a strict isolated benchmark or hardware feedback latency.

| Arm | Cold replay seconds | Cached replay seconds | Reported peak process RSS (KiB) |
|---|---:|---:|---:|
| R12 | 6.51 | 1.84 | 197,692 |
| Stateful128 | 9.21 | 3.06 | 229,304 |
| Stateful512 | 9.47 | 2.73 | 243,656 |
| Syndrome reservoir | 9.96 | 2.93 | 247,892 |

The classical cost increases; no speed or memory-saving claim is made for R13 decoding. Retain the narrower stateful beam for routine operation pending wider stress validation. Reservoir expansion trades a bounded increase in classical memory for better recovery of rare residual syndromes.

## 6. Verification and reproduction

59 regression tests and 10 subtests passed. The independent small-code test exhaustively forwards every no/one-fault mechanism across all three actual stages from a nonzero incoming physical frame and compares every translated observation likelihood/class against the filter. Tests independently verify recovery-gate probability updates, finite beam pruning/normalization, syndrome reservoir coverage, real R12 collision-witness recovery, compact encoded-state correction, and observed-only branch decisions. Earlier R9–R12 and frozen CSS regressions remain unchanged.

```sh
export PYTHONPATH=src:scripts
for ARM in r12 static128 state128 state512; do
  python scripts/benchmark_spacetime_qec_r13.py docs/evidence/axiom-r13-spacetime-qec "$ARM"
done
for ARM in r12 state128 reservoir128; do
  python scripts/benchmark_spacetime_qec_r13.py docs/evidence/axiom-r13-spacetime-qec "$ARM" --forced-only
done
python scripts/audit_spacetime_obstruction_r13.py docs/evidence/axiom-r13-spacetime-qec
PYTHONPATH=src python -m pytest -q tests/test_spacetime_information_qec_r13.py
```

Receipts: [R12 control](evidence/axiom-r13-spacetime-qec/r12.json), [static prior control](evidence/axiom-r13-spacetime-qec/static128.json), [state128](evidence/axiom-r13-spacetime-qec/state128.json), [state512](evidence/axiom-r13-spacetime-qec/state512.json), [reservoir new forced panel](evidence/axiom-r13-spacetime-qec/reservoir128-fresh-reservoir-panel.json), [fresh R12 forced control](evidence/axiom-r13-spacetime-qec/r12-fresh-reservoir-panel.json), [fresh state128 forced control](evidence/axiom-r13-spacetime-qec/state128-fresh-reservoir-panel.json), [exact finite collision audit](evidence/axiom-r13-spacetime-qec/spacetime-obstruction.json).

Next target: certify larger spacetime fault sets, jointly optimize posterior support/decoding latency and physical extraction cost, explicitly account for omitted probability mass on dirty-input higher-order channels, and validate coherent non-Pauli hardware errors and feedback timing. No physical-hardware or competition-submission claim.

### Additional completed guard arms

The belief-directed extra-probe variant completed the same 20,000-trajectory main evaluation: 60/12,000 three-cycle and 63/8,000 eight-cycle final failures, versus 58 and 59 for fixed stateful128. The extra probe is not promoted, despite a better forced idle-heavy outcome.

A separate fresh-seed full stochastic reservoir guard used 4,000 three-cycle and 3,200 eight-cycle trials per arm across the four profiles (21,600 total):

| Guard arm | Three-cycle final failures / 4,000 | Eight-cycle final failures / 3,200 | Eight-cycle aggregate cycle failures |
|---|---:|---:|---:|
| R12 | 27 | 24 | 186 |
| Stateful128 | 27 | 21 | 170 |
| Syndrome reservoir | 26 | 21 | 170 |

The reservoir did not regress the pooled guard counts and preserves its strong conditional clean-continuation result; the modest count differences do not establish statistical superiority. Its wider memory cap and CPU cost remain practical tradeoffs. The guard is independently reproducible with `--guard --three 1000 --eight 800` on `r12`, `state128`, and `reservoir128`; the extra-probe arm is `state128_probe`. See [reservoir guard](evidence/axiom-r13-spacetime-qec/reservoir128-guard.json), [R12 guard](evidence/axiom-r13-spacetime-qec/r12-guard.json), [state128 guard](evidence/axiom-r13-spacetime-qec/state128-guard.json), [extra-probe evaluation](evidence/axiom-r13-spacetime-qec/state128_probe.json).
