# AXIOM R15 — selective fault containment without full-cat overhead

**Scope:** opt-in research on the same rank-exchange 64-data/12-logical CSS code and R13 20-ancilla stateful architecture. This is a finite stochastic-Pauli physical-circuit simulation and verified singleton containment result, not a physical threshold or universal fault-tolerance proof. R13 remains the frozen control.

## 1. Design

R14's full verified-cat round attained a structural fault-containment property but lost the realistic noisy comparison because it measured all 52 checks with a slow cat circuit. R15 applies the same verified primitive only to **actual conditional single-check probes** in the fast R13 architecture:

- Retain the 703-CNOT, 47-tick base round and the existing observed-only trigger policy. Estimate probe risk on the four development noise profiles from the modeled frequency of each actual single-check branch and its ordinary hook-error mechanism burden.
- The four highest risk branches are Z17, Z13, Z11 and Z19. A broader candidate guards all 25 single-check branches used by the frozen policy; other full-axis and full confirmation measurements are unchanged.
- For each guarded check, construct a full-weight cat (one cat wire per data site), physically verify even parity checks before any data interaction, reject faulty preparation, uncompute/discard without touching the data and retry once. Actual verification and retry-marker observations go into the posterior. A failed second preparation explicitly aborts.
- On actual clean/corrupt accepted paths, the observed-only R12 branch-aware and R13 spacetime decoders consume the relevant effective physical mechanism signatures. The effective singleton map directly replays every verification rejection. The dynamic retry likelihood for multiple faults is still a bounded approximation (the fixed nominal branch-survival weights and XOR-composed effective singleton paths do not enumerate all noisy retry combinations). The actual stochastic simulator does execute rejection, discard, retry and recovery noise on the observed branch; its results are the admission guard.
- A separate base-round guard overlaps one selected verified cat check with plain same-axis measurements. The physical scheduler verifies preparation before cat/data gates, removes those gates on observed rejection, completes the other measurements and performs an actual retry. Primary syndrome slots remain canonical. This candidate and the alternative temporal partitions are kept as negative controls.

The opt-in entry point is `axiom_gtc.selective_cat_spacetime_qec.rank_exchange_guarded_spacetime(limit=4,beam=128)`; `limit=64` covers the 25 active single-check branches. It exposes `reset()`, `execute()`, and `apply_to_sector()` (actual physical Pauli recovery). Conditional verification rejection, retry and abort are observed, not ideal terminal-syndrome accesses. This changes neither the R13 default nor the logical code.

## 2. Exact targeted fault-containment certificate

All ordinary location alternatives on the guarded single-check modules were enumerated (CNOT 15 Pauli variants; idle 3; harmful basis-flip preparation and readout flip). Each accepted cat's physical data mask is classified modulo the stabilizer group. Actual rejected preparation is directly forwarded through a disconnected discard and clean retry. Correlated-idle events are separate two-data-site error mechanisms.

| Selective policy | Guarded conditional checks | Ordinary singleton alternatives | Raw residual outside radius one | Direct rejected-preparation replays |
|---|---:|---:|---:|---:|
| Four highest-risk checks | 4 | 18,568 | **0** | 668 |
| All active single-check probes | 25 | **117,080** | **0** | 4,248 |

All modeled correlated-idle singleton mechanisms remain within radius two. This is a property of the guarded probe modules, NOT of the entire unmodified R13 extraction path. A single ordinary fault in a guarded full cat cannot propagate to two or more data sites modulo stabilizers on the modeled accepted/retry branch.

Each top-four check originally measures 12 data interactions in 14 ticks. Its verified cat uses 38 CNOTs and 19 nominal ticks; it preserves the same coherent stabilizer measurement and requires no more than the original 20 allocated ancillas (84 total wires). The added cost occurs only when that action actually fires.

## 3. Matched base + selected first-probe data-gate faults

Two independent seeds of 512 per held-out continuation-noise profile. The exact same base mechanism draws, chosen single-check action, physical check/data CNOT site and Pauli alternatives are matched. The first pair is forced; actual confirmation, recovery and subsequent cycle receive the indicated stochastic noise. Direct physical forward propagation verifies matched cases.

| Metric / 1,024 trials | R13 | R15 guarded probes |
|---|---:|---:|
| Additional probe fault outside radius one | **430** | **0** |
| Additional probe fault outside radius two | 331 | 0 |
| First-cycle strict failure, mixed noise | 23 | 21 |
| Next-cycle strict failure, mixed noise | 13 | 12 |
| First-cycle strict failure, idle-heavy | 56 | 53 |
| Next-cycle strict failure, idle-heavy | 33 | 34 |

The four-check and all-active-check variants have identical results on this targeted panel because it matches the same four selected branches. The main gain is **architectural propagation containment, not another claimed major reduction in full decoded logical failure**. Under idle-heavy subsequent noise, the next-cycle strict metric actually regresses by one case. All cases remain finite conditional stress tests, not unconditional error rates.

## 4. Full stochastic integration guard

Four complete arms, each 14,000 fresh trajectories (8,000 three-cycle and 6,000 eight-cycle) across four held-out noise profiles. Every actual active extraction/probe/confirmation/recovery location receives its modeled stochastic faults; unused potential suffix faults are discarded after observed rejection, a rejected suffix and retry are independently drawn, and residual errors persist between cycles. Matched potential seeds are used; actual paths can diverge. Every arm physically replays 16 trials per profile/cycle panel.

| Architecture | Final strict failures after three cycles / 8,000 | After eight cycles / 6,000 | Eight-cycle aggregate cycle failures | Mean extraction CNOTs/cycle (8-cycle) | Mean ticks/cycle (8-cycle) |
|---|---:|---:|---:|---:|---:|
| R13 stateful128 | 48 | 43 | 261 | 717.353 | 48.030 |
| Guard top 4 single-check probes | 48 | 43 | 261 | 717.413 | 48.041 |
| **Guard all 25 active single-check probes** | **48** | **43** | **261** | **717.455** | **48.052** |
| One guarded base check (X18, nine segments) | 69 | 69 | 429 | 743.678 | 65.480 |

**All active conditional probes attain the targeted containment property while incurring only about 0.102 additional CNOT/cycle and 0.022 additional ticks/cycle on this eight-cycle panel** (0.014% and 0.046% respectively). The three- and eight-cycle strict failure counts and aggregate eight-cycle failures are identical to the R13 control. The all-probe arm executed one actual verification retry, with no abort. Equal finite observed counts are not statistical equivalence or a guaranteed universal reliability result.

The guarded base variant loses: 69/8,000 and 69/6,000 versus 48 and 43; do not promote it. The fast original base remains unchanged. The all-active conditional-probe option is the most promising selective fault-contained candidate, but remains opt-in pending higher-order and physical validation.

## 5. Spacetime compiler controls — negative results retained

1. **21 actual temporal/segmented designs**: partition opposite-axis complete checks into multiple temporal groups, canonicalize observation bits, and rank using development no/one-event risk and resource costs. The R13 baseline remains best in the tested group; the selected guarded base X18 k9 has nominal worst-profile score 1.830 times baseline. Its actual full stochastic result above confirms the overhead disadvantage. Dynamic guarded-base ranking is only a nominal survival model, not an exact retry probability bound.
2. **123 actual joint X/Z partial-order schedules**: allow mixed-axis ancilla lifetimes while imposing the same relative order on every shared data wire for each pair of checks. Because CSS X/Z stabilizer overlap is even, cross-axis commutator parity is zero; actual physical pullback independently verifies each schedule. All maintain 703 CNOTs and the canonical readout. The minimum screened depth is 49 ticks versus R13's 47. Sixteen preselected schedules received the full development risk evaluation; the best achieved score 1.113 at 52 ticks. None is promoted. This is evidence against this constrained interleaving strategy, not an impossibility of better mixed-axis scheduling.

These failed controls are important. Selective physical protection is useful at low exposure, but increasing the amount of guarded base extraction or restricting joint scheduling in this particular way does not improve the system.

## 6. Reproduction

68 regression tests and 10 subtests passed. The user-facing entry point is tested on actual guarded probe rejection and physical recovery. Tests additionally compare canonical temporal and joint mixed-axis measurement pullbacks, directly replay effective base singleton signatures and rejected branches, verify guarded single-check raw radius-one containment and failed retry behavior. Earlier R9–R14 regressions remain unchanged.

```sh
export PYTHONPATH=src:scripts
python scripts/search_selective_cat_r15.py docs/evidence/axiom-r15-selective-cat
python scripts/search_joint_order_r15.py docs/evidence/axiom-r15-selective-cat
for ARM in r13 probe4 probeall baseguard; do
  python scripts/benchmark_selective_cat_r15.py docs/evidence/axiom-r15-selective-cat "$ARM"
done
PYTHONPATH=src python -m pytest -q tests/test_selective_cat_spacetime_qec_r15.py
```

Receipts: [R13 control](evidence/axiom-r15-selective-cat/r13.json), [guarded top four](evidence/axiom-r15-selective-cat/probe4.json), [all active guarded checks](evidence/axiom-r15-selective-cat/probeall.json), [guarded base negative control](evidence/axiom-r15-selective-cat/baseguard.json), [temporal design search](evidence/axiom-r15-selective-cat/search.json), [joint order search](evidence/axiom-r15-selective-cat/joint-search.json).

**Next:** reduce the remaining base and final-confirmation hook exposure without extra latency; use observed spacetime history and selective containment-aware measurements to avoid unnecessary full confirmations. Complete dynamic higher-order retry posterior, independent physical hardware noise and threshold validation remain open. No competition submission claim.
