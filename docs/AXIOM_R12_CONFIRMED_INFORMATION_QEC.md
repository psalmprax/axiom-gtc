# AXIOM R12 — actual conditional confirmation for cross-stage faults

**Scope:** opt-in experimental quantum error correction on the same rank-exchange 64-data/12-logical CSS code, using the R11-20 streamed base circuit (20 allocated ancillas, 84 total wires, 703 CNOTs and 47 ticks on the clean base path). No physical hardware result or universal fault-tolerance claim. R11 and previous benchmarks are unchanged.

## 1. Addressing the specific R11 obstacle

R11's full conditional probe may itself introduce faults. A base fault and a first-probe fault can mimic a different physical error because the actual observed syndrome history is incomplete. R12 adds a **physical, branch-dependent second observation**, not an ideal terminal-syndrome oracle.

- First-probe decisions retain the frozen R11 policy and 55 physically executable full-axis/single-check choices.
- The posterior incorporates all distinct-location base/base and base/first-probe pairs. Exact multiplicity is preserved by grouping signatures by recorded history, quotient, channel and physical location. Mathematical classes label mechanisms offline, not online inputs.
- After observing the first probe, the adaptive controller chooses no confirmation, Z, X or both axes. It minimizes normalized posterior class confusion across the development profiles and mixes 85% of the conditional cross-fault objective with 15% general posterior risk. Added confirmation noise is charged pessimistically. Neither the actual error, perfect terminal syndrome nor logical information is available to this decision.
- When confirmation is selected, the circuit physically measures its checks on the live data. The decoder additionally models base/confirmation fault pairs with a clean first probe, alongside all original two-event explanations. It aggregates probabilities under the actual branch survival factor; above the explicit bucket-product cap it falls back rather than silently dropping probability mass. The no-fault path remains unchanged.
- Optional hook flags prepare, interact and read out a separate flag ancilla around each active check. The total width remains limited through paired-ancilla reuse. Exact ideal Pauli pullback of every primary and flag output and the output logical channel is verified. Full flagged confirmation has 807 CNOTs, 112 ticks and 104 measurements versus 703, 47 and 52 for plain confirmation. Flagging is an experimental alternative, not the default.

An executable opt-in entry point is `axiom_gtc.confirmed_information_qec.rank_exchange_confirmed_circuit(width=20, policy="adaptive")`. `execute()` returns the actual observations and recovery mask, and `apply_to_sector()` applies the actual physical correction gates and optional noise. Use `policy="none"` for the matched two-stage control or `policy="always"` for a matched full-confirmation arm. The flag alternatives are explicit `flag_first` and `flag_confirmation` options.

## 2. Matched forced base + first-probe fault panel

The first two faults are matched across the three plain arms: same base mechanism, same actual conditional first probe, same check/data CNOT and Pauli mechanism (data-only stress), or same uniformly drawn physical probe location and Pauli alternative (all-location stress). Two independent seeds, 1,024 cases each. Actual confirmation is executed on its selected branch, clean in this initial panel; correction is noisy only in the subsequent stress panel. Direct forward replays check actual histories and residuals.

| Arm | Data-CNOT pair strict failures / 1,024 | All-location pair strict failures / 1,024 |
|---|---:|---:|
| R11-matched order-two control, no confirmation | 841 | 807 |
| Always confirm | 6 | 14 |
| R12 adaptive confirmation | 6 | 14 |

**99.29% and 98.27% relative reduction** on these panels. Adaptive confirmation executes 945/1,024 and 972/1,024 confirmations respectively, using 577,680 and 616,967 confirmation CNOTs versus 719,872 for always-confirm in either panel. These are forced conditional pairs, not unconditional logical failure probabilities. The added confirmation is not an oracle: even a clean finite physical measurement may fail to resolve an observational equivalence class.

## 3. Fresh forced data-CNOT pairs with actual noisy confirmation and recovery

Three new panels of 1,536 matched base+first-probe data-gate fault cases per arm, with every additional confirmation location sampled from the specified independent stochastic channels, including correlated idle pair events. Physical recovery gates also receive independent Pauli noise. The first pair remains forced; all other noise in this panel is conditional on actual confirmation/actual recovery. The third profile uses ten times the idle-heavy extraction rates and ten times its recovery rate. No assumption of clean confirmation is made.

| Confirmation/recovery noise profile | No confirmation | Always confirm | Adaptive confirm | Adaptive reduction vs no confirmation |
|---|---:|---:|---:|---:|
| Mixed, recovery 1e-4 | 1,215/1,536 | 40/1,536 | 29/1,536 | 97.61% |
| Idle-heavy, recovery 5e-4 | 1,246/1,536 | 88/1,536 | 77/1,536 | 93.82% |
| 10× idle-heavy, recovery 5e-3 | 1,217/1,536 | 568/1,536 | 463/1,536 | 61.96% |

Adaptive confirmation had 23, 61 and 516 actual additional confirmation faults on these respective panels. Each arm uses the same base/first data-gate fault draws and potential noise seed; the selected confirmation circuits can differ. The high-stress residual failure is substantial. Success in the clean panel alone would overstate the result.

## 4. End-to-end stochastic reliability/resource guard

Three plain arms, each 48,000 fresh full stochastic trajectories: four held-out profiles, 8,000 one-cycle and 4,000 three-cycle trials each. All stages draw actual independent location faults; only selected probes execute, recovery noise is applied at actual correction sites, and residuals carry into subsequent cycles. These are identical base/probe seeds across arms, except once residual errors cause branches to diverge. Results pool equally sized profile panels and cannot be generalized to arbitrary hardware.

| Arm | One-cycle strict failure / 32,000 | Three-cycle final strict failure / 16,000 | Mean CNOTs/cycle (one-cycle) | Mean ticks/cycle |
|---|---:|---:|---:|---:|
| No confirmation | 149 (0.465625%) | 98 (0.6125%) | 707.698 | 47.370 |
| Always confirm | 146 (0.45625%) | 98 (0.6125%) | 716.375 | 47.950 |
| Adaptive confirm | 146 (0.45625%) | 98 (0.6125%) | 716.238 | 47.942 |

The adaptive method has approximately 1.21% additional mean extraction CNOTs versus the matched R11-style control. Its three-cycle error count is identical. The small one-cycle difference is not a statistically established reliability improvement. The important gain is the conditional paired-fault case, without a measured pooled three-cycle regression; this does not prove noninferiority under every noise profile.

## 5. Remaining obstruction and actual flags

The new final confirmation can still fail. In the forced **base plus final confirmation** panel with a clean first probe, the plain adaptive circuit had 471/1,024 strict failures (the same as always-confirm). In the genuine always-confirm three-extraction-event stress panel it failed 507/512; the adaptive arm attempted a third event only when its final probe fired (482/512 attempts). The decoder is order two, not a three-fault recovery guarantee.

On a separate matched **base + final data-CNOT fault** panel (1,536 cases, always-confirm, clean first probe), plain confirmation had 703 strict failures and 374 outside-radius-one failures. Flagged final confirmation had 641 strict and 266 outside-radius-one failures with 827 actual observed flag outputs. That is an 8.82% strict and 28.88% radius-one containment improvement conditional on matched data CNOT faults, but the flagged confirmation requires additional idle time. It is not promoted as a full-channel improvement on that evidence.

An exhaustive final single-fault mechanism collision census finds 871 ambiguous observation histories for plain confirmation and 1,633 for the longer flagged confirmation (different circuit sizes). Neither census contains a collision with the same observation AND same terminal syndrome but different logical class on this fixed-base/clean-first, one-final-fault subchannel. Strict ambiguities do exist. A physically replayed witness uses the same base readout flip and either XX or YY on the same final correlated-idle location: identical actual base/probe/confirmation history, different residual syndrome. No deterministic observed-only correction can exactly restore both. This is **not** a logical-error impossibility proof and not an argument for silently applying an ideal final syndrome measurement. It identifies the remaining issue as end-of-measurement residual error containment and repeated-cycle handling.

## 6. Reproduction and tests

52 regression tests and 10 subtests passed. The new small-code independent exhaustive decoder replay includes base/base, base/first-probe and base/confirmation pairs, distinct-location multiplicities, actual flag hook events, exact ideal measurement and logical pullback, physical three-stage fault propagation and physical recovery masks. Large simulations independently replay actual forward circuits on the specified samples, including actual noisy confirmation. Existing R9/R10/R11 and frozen CSS regressions remain unchanged.

```sh
export PYTHONPATH=src:scripts
for ARM in plain_none plain_always plain_adaptive; do
  python scripts/benchmark_confirmed_qec_r12.py docs/evidence/axiom-r12-confirmed-qec "$ARM"
  python scripts/benchmark_noisy_confirmation_r12.py docs/evidence/axiom-r12-confirmed-qec "$ARM"
done
for ARM in plain_always plain_flagconfirm; do
  python scripts/benchmark_last_stage_flags_r12.py docs/evidence/axiom-r12-confirmed-qec "$ARM"
done
python scripts/audit_confirmation_obstruction_r12.py docs/evidence/axiom-r12-confirmed-qec
PYTHONPATH=src python -m pytest -q tests/test_confirmed_information_qec_r12.py
```

Receipts: [matched control](evidence/axiom-r12-confirmed-qec/plain_none.json), [always-confirm](evidence/axiom-r12-confirmed-qec/plain_always.json), [adaptive](evidence/axiom-r12-confirmed-qec/plain_adaptive.json), [noisy stress control](evidence/axiom-r12-confirmed-qec/plain_none-noisy-stress.json), [always-confirm noisy stress](evidence/axiom-r12-confirmed-qec/plain_always-noisy-stress.json), [adaptive noisy stress](evidence/axiom-r12-confirmed-qec/plain_adaptive-noisy-stress.json), [plain final gate stress](evidence/axiom-r12-confirmed-qec/plain_always-last-stage.json), [flagged final gate stress](evidence/axiom-r12-confirmed-qec/plain_flagconfirm-last-stage.json), [ambiguity census and witness](evidence/axiom-r12-confirmed-qec/confirmation-obstruction.json).

Next target: reduce *final confirmation* residual coset ambiguity with spacetime checks, equivalent-observation classes and stateful decoding across extraction cycles. A comparison should distinguish contained residual errors from actual logical corruption and preserve R11/R12 resource benchmarks. Coherent non-Pauli hardware errors, leakage and feedback latency still require independent physical validation.

### Exploratory flagged alternatives

The first-probe-flagged full stochastic variants and the additional flagged-confirmation noisy stress run were not completed. Completed exploratory rows are preserved separately and excluded from the three-arm primary totals. The first mixed-profile flagged-confirmation noisy stress row had 71/1,536 strict failures versus 29/1,536 for plain adaptive, reflecting the additional noisy circuit exposure. That single row is not a full-channel comparison; it is a reason not to promote the heavier option. The matched final data-CNOT flag panel and the complete ambiguity census above are completed and independent of these truncated runs.
